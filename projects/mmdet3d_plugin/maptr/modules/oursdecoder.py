import torch
import torch.nn as nn
import numpy as np
from torch_scatter import scatter_mean
from mmcv.cnn.bricks.registry import (ATTENTION,
                                      TRANSFORMER_LAYER,
                                      POSITIONAL_ENCODING,
                                      TRANSFORMER_LAYER_SEQUENCE)
from mmdet.models.utils.transformer import inverse_sigmoid
from mmcv.cnn.bricks.transformer import TransformerLayerSequence, BaseTransformerLayer

def denormalize_2d_pts(pts, pc_range):
    new_pts = pts.clone()
    new_pts[...,0:1] = (pts[..., 0:1]*(pc_range[3] -
                            pc_range[0]) + pc_range[0])
    new_pts[...,1:2] = (pts[...,1:2]*(pc_range[4] -
                            pc_range[1]) + pc_range[1])
    return new_pts

@TRANSFORMER_LAYER_SEQUENCE.register_module()
class OursDecoder(TransformerLayerSequence):
    """Implements the decoder in DETR3D transformer.
    Args:
        return_intermediate (bool): Whether to return intermediate outputs.
        coder_norm_cfg (dict): Config of last normalization layer. Default：
            `LN`.
    """

    def __init__(self, *args, bev_H, bev_W,
                 embed_dims,
                 pc_range,
                 pv_down_scale, return_intermediate=False, **kwargs):
        super(OursDecoder, self).__init__(*args, **kwargs)
        self.return_intermediate = return_intermediate
        self.fp16_enabled = False

        self.bev_H = bev_H
        self.bev_W = bev_W
        self.embed_dims = embed_dims
        self.pc_range = pc_range

        self.num_pv_kp = 50
        self.num_classes = 3
        self.down_scale = pv_down_scale  # pv down scale

        # Conv Layer
        self.bev2kp = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims, 3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
        )

        # project to pv
        self.kp_layer1 = nn.Sequential(
            nn.Conv2d(embed_dims, self.num_classes, 3, stride=1, padding=1),
            nn.BatchNorm2d(self.num_classes),
            nn.ReLU(True),
        )
        self.kp_layer2 = nn.Sequential(
            nn.Conv2d(self.num_classes, self.num_classes, 3, stride=1, padding=1),
            # nn.BatchNorm2d(self.num_classes),
            nn.ReLU(True),
            nn.Conv2d(self.num_classes, self.num_classes, 3, stride=1, padding=1),
        )
        #
        self.pv_layer = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, self.num_classes, kernel_size=3, stride=1, padding=1),
        )

    def pv_fuse(self,
                pv_feats,
                pv_heatmap,
                ):
        pv_feats = pv_feats.flatten(0,1)
        pv_feats_ = self.pv_layer(pv_feats)
        upsample = nn.Upsample(size=pv_heatmap.shape[-2:], mode='bilinear')
        pv_fused = (pv_heatmap + upsample(pv_feats_)).sigmoid()

        return pv_fused


    def get_pv_heatmap(self, bev_heatmap, lidar2img, lidar_h_list, ori_shape, pad_shape):
        bs = len(lidar2img)
        num_cam = 6
        _,_,hmap_h, hmap_w = bev_heatmap.shape
        coords_x = torch.linspace(self.pc_range[0], self.pc_range[3], hmap_w)
        coords_y = torch.linspace(self.pc_range[1], self.pc_range[4], hmap_h)
        coords_z = torch.zeros(hmap_h, hmap_w, 1)
        ones2d = torch.ones(hmap_h, hmap_w, 1)
        coords = torch.stack(torch.meshgrid(coords_y, coords_x)).permute(1, 2, 0)
        coords = torch.cat((coords, coords_z, ones2d),dim=-1)
        batch_coords = coords.unsqueeze(0).unsqueeze(0).repeat(bs,num_cam, 1,1,1)
        for batch_i in range(bs):
            batch_coords[batch_i,..., 2] -= lidar_h_list[batch_i]
        batch_coords = batch_coords.flatten( 0,1).to(bev_heatmap.device)

        pv_h = pad_shape[0]//self.down_scale
        pv_w = pad_shape[1]//self.down_scale
        lidar2img_list = [mat for batch_mat in lidar2img for mat in batch_mat]
        lidar2img_tensor = torch.from_numpy(np.stack(lidar2img_list)).float().to(bev_heatmap.device)
        coords2pv = torch.bmm(batch_coords.flatten(1,2), lidar2img_tensor)

        coords2pv = torch.cat([
            coords2pv[..., :2] / torch.maximum(
                coords2pv[..., 2:3], torch.ones_like(coords2pv[..., 2:3]) * 1e-5),
            coords2pv[..., 2:]
        ], dim=-1)
        x = coords2pv[..., 0]/self.down_scale
        y = coords2pv[..., 1]/self.down_scale
        valid = (x >= 0) * (y >= 0) * (x <= pv_w) \
                * (y <= pv_h) * (coords2pv[..., 2] > 0)

        heatmap = bev_heatmap.repeat(num_cam,1,1,1).permute(0,2,3,1)


        canvas = torch.zeros((bs * num_cam,
                              pv_h,
                              pv_w, self.num_classes),
                             dtype=torch.float32,
                             device=bev_heatmap.device)
        ind_flatten = (x.int().long() + y.int().long() * \
                       pv_w) * valid.long()
        ind_flatten = ind_flatten.unsqueeze(-1).repeat(1,1,self.num_classes)
        heatmap_flatten = heatmap.flatten(1,2)
        canvas = canvas.flatten(1,2)
        scatter_mean(heatmap_flatten, ind_flatten, out=canvas, dim=1)
        canvas = canvas.unflatten(1,(120,200))

        return canvas

    def project_bev2pv(self, pts_coords, pts_scores, lidar2img_list, lidar_h_list, ori_shape):
        bs = len(lidar2img_list)

        # denorm pts
        pts_coords = denormalize_2d_pts(pts_coords, self.pc_range)

        pts_coords_list = []
        pts_mask_list = []
        zeros = torch.zeros((self.num_pv_kp, 1), device=pts_coords.device)
        ones = torch.ones((self.num_pv_kp, 1), device=pts_coords.device)
        for batch_idx in range(bs):
            bev_coords = pts_coords[batch_idx]

            lidar_param = torch.from_numpy(np.stack(lidar2img_list[batch_idx])).float().to(pts_coords.device)

            lidar_coords = torch.cat((bev_coords, zeros - lidar_h_list[batch_idx], ones), dim=-1)
            img_coords = torch.matmul(lidar_coords.unsqueeze(0), lidar_param)

            img_coords = torch.cat([
                img_coords[..., :2] / torch.maximum(
                    img_coords[..., 2:3], torch.ones_like(img_coords[..., 2:3]) * 1e-5),
                img_coords[..., 2:]
            ], dim=-1)
            pts_coords_list.append(img_coords)

            x = img_coords[..., 0] # / ori_shape[1] * (W - 1)
            y = img_coords[..., 1] # / ori_shape[0] * (H - 1)
            valid = (x >= 0) * (y >= 0) * (x <= 2*ori_shape[1]) \
                    * (y <= 2*ori_shape[1]) * (img_coords[..., 2] > 0)

            pts_mask_list.append(valid)


        return torch.stack(pts_coords_list), pts_scores.unsqueeze(1).expand(-1,6,-1,-1), torch.stack(pts_mask_list)


    def forward(self,
                query,
                key,
                value,
                pv_feats,
                *args,
                reference_points=None,
                reg_branches=None,
                key_padding_mask=None,
                **kwargs):
        """Forward function for `Detr3DTransformerDecoder`.
        Args:
            query (Tensor): Input query with shape
                `(num_query, bs, embed_dims)`.
            reference_points (Tensor): The reference
                points of offset. has shape
                (bs, num_query, 4) when as_two_stage,
                otherwise has shape ((bs, num_query, 2).
            reg_branch: (obj:`nn.ModuleList`): Used for
                refining the regression results. Only would
                be passed when with_box_refine is True,
                otherwise would be passed a `None`.
        Returns:
            Tensor: Results with shape [1, num_query, bs, embed_dims] when
                return_intermediate is `False`, otherwise it has shape
                [num_layers, num_query, bs, embed_dims].
        """
        output = query

        lidar2img_list = []
        lidar_h_list = []
        for meta in kwargs['img_metas']:
            lidar2img_list.append(meta['lidar2img'])
            lidar_h_list.append((meta['lidar2global'][2,-1]))
        pad_shape = meta['pad_shape'][0]
        ori_shape = meta['ori_shape'][0]

        bev_embeds = value
        bev_embeds = bev_embeds.permute(1,2,0)
        bev_embeds = bev_embeds.unflatten(-1, (self.bev_H, self.bev_W))
        kp_embeds = self.bev2kp(bev_embeds)

        # kp supervision branch
        bev_heatmap = self.kp_layer1(kp_embeds)

        pv_heatmap = self.get_pv_heatmap(bev_heatmap, lidar2img_list, lidar_h_list, ori_shape, pad_shape)
        pv_heatmap = self.kp_layer2(pv_heatmap.permute(0,3,1,2))
        pv_heatmap = self.pv_fuse(pv_feats, pv_heatmap)

        # bev kp mask
        upsample = nn.Upsample(size=bev_embeds.shape[-2:], mode='bilinear')
        bev_kp_mask = upsample(kp_embeds)
        value = bev_kp_mask * bev_embeds
        value = value.flatten(-2,-1).permute(2,0,1)

        intermediate = []
        intermediate_reference_points = []
        for lid, layer in enumerate(self.layers):

            reference_points_input = reference_points[..., :2].unsqueeze(
                2)  # BS NUM_QUERY NUM_LEVEL 2
            output = layer(
                output,
                key,
                value,
                *args,
                reference_points=reference_points_input,
                key_padding_mask=key_padding_mask,
                **kwargs)
            output = output.permute(1, 0, 2)

            if reg_branches is not None:
                tmp = reg_branches[lid](output)

                # assert reference_points.shape[-1] == 2

                new_reference_points = torch.zeros_like(reference_points)
                new_reference_points = tmp + inverse_sigmoid(reference_points)
                # new_reference_points[..., 2:3] = tmp[
                #     ..., 4:5] + inverse_sigmoid(reference_points[..., 2:3])

                new_reference_points = new_reference_points.sigmoid()

                reference_points = new_reference_points.detach()

            output = output.permute(1, 0, 2)
            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(
                intermediate_reference_points), pv_heatmap

        return output, reference_points, pv_heatmap

