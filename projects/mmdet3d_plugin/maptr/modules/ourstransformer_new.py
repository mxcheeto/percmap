import copy
import torch
import torch.nn as nn
import numpy as np
from torch_scatter import scatter_mean
from torch.nn.init import normal_
import torch.nn.functional as F
from mmdet.models.utils.builder import TRANSFORMER
from mmcv.cnn import Linear, bias_init_with_prob, xavier_init, constant_init, normal_init
from mmcv.runner.base_module import BaseModule, ModuleList, Sequential
from mmcv.cnn.bricks.transformer import build_transformer_layer_sequence
from torchvision.transforms.functional import rotate
from projects.mmdet3d_plugin.bevformer.modules.temporal_self_attention import TemporalSelfAttention
from projects.mmdet3d_plugin.bevformer.modules.spatial_cross_attention import MSDeformableAttention3D
from projects.mmdet3d_plugin.bevformer.modules.decoder import CustomMSDeformableAttention
from .builder import build_fuser, FUSERS
from typing import List


@TRANSFORMER.register_module()
class OursTransformerNew(BaseModule):
    """Implements the Detr3D transformer.
    Args:
        as_two_stage (bool): Generate query from encoder features.
            Default: False.
        num_feature_levels (int): Number of feature maps from FPN:
            Default: 4.
        two_stage_num_proposals (int): Number of proposals when set
            `as_two_stage` as True. Default: 300.
    """

    def __init__(self,
                 bev_H,
                 bev_W,
                 pv_H,
                 pv_W,
                 num_vec_one2one,
                 num_vec_one2many,
                 k_one2many,
                 num_pts_per_vec,  # one bbox
                 pc_range,
                 pv_down_scale,
                 num_feature_levels=4,
                 num_cams=6,
                 z_cfg=dict(
                    pred_z_flag=False,
                    gt_z_flag=False,
                 ),
                 two_stage_num_proposals=300,
                 fuser=None,
                 encoder=None,
                 decoder=None,
                 embed_dims=256,
                 rotate_prev_bev=True,
                 use_shift=True,
                 use_can_bus=True,
                 can_bus_norm=True,
                 use_cams_embeds=True,
                 rotate_center=[100, 100],
                 modality='vision',
                 feat_down_sample_indice=-1,
                 **kwargs):
        super(OursTransformerNew, self).__init__(**kwargs)
        if modality == 'fusion':
            self.fuser = build_fuser(fuser) #TODO
        # self.use_attn_bev = encoder['type'] == 'BEVFormerEncoder'
        self.use_attn_bev = 'BEVFormerEncoder' in encoder['type']
        self.encoder = build_transformer_layer_sequence(encoder)
        self.decoder = build_transformer_layer_sequence(decoder)
        self.embed_dims = embed_dims
        self.num_feature_levels = num_feature_levels
        self.num_cams = num_cams
        self.fp16_enabled = False

        self.rotate_prev_bev = rotate_prev_bev
        self.use_shift = use_shift
        self.use_can_bus = use_can_bus
        self.can_bus_norm = can_bus_norm
        self.use_cams_embeds = use_cams_embeds

        self.two_stage_num_proposals = two_stage_num_proposals
        self.z_cfg=z_cfg
        self.init_layers()
        self.rotate_center = rotate_center
        self.feat_down_sample_indice = feat_down_sample_indice

        self.k_one2many = k_one2many

        # self.num_vec_one2one = num_vec_one2one
        # self.num_vec_one2many = num_vec_one2many
        # self.num_pts_per_vec = num_pts_per_vec

        # pv fuse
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

        # pv heatmap to query
        self.down = (nn.Sequential(
            nn.Conv2d(self.num_classes, embed_dims, 3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
        ))
        # self.para = nn.Linear(self.num_cams*(bev_W//4)*(bev_H//4), (num_vec_one2one+num_vec_one2many)*num_pts_per_vec )
        # self.filter = nn.Parameter(torch.FloatTensor(self.num_cams*(pv_W//pv_down_scale//8)*(pv_H//pv_down_scale//8),
        #                                              (num_vec_one2one+num_vec_one2many)*num_pts_per_vec ),
        #                            requires_grad=True)
        conv_in = self.num_cams * (pv_W // pv_down_scale // 8) * (pv_H // pv_down_scale // 8)
        conv_out = num_vec_one2one * num_pts_per_vec
        self.filter = nn.Conv1d(conv_in, conv_out,1)

        self.enh = nn.Conv2d(self.embed_dims*2, self.embed_dims, 1)

    def pv_fuse(self,
                pv_feats,
                pv_heatmap,
                ):
        pv_feats = pv_feats.flatten(0, 1)
        pv_feats_ = self.pv_layer(pv_feats)
        upsample = nn.Upsample(size=pv_heatmap.shape[-2:], mode='bilinear')
        pv_fused = pv_heatmap + upsample(pv_feats_)

        return pv_fused

    def init_layers(self):
        """Initialize layers of the Detr3DTransformer."""
        self.level_embeds = nn.Parameter(torch.Tensor(
            self.num_feature_levels, self.embed_dims))
        self.cams_embeds = nn.Parameter(
            torch.Tensor(self.num_cams, self.embed_dims))
        self.reference_points = nn.Linear(self.embed_dims, 2) if not self.z_cfg['gt_z_flag'] \
                            else nn.Linear(self.embed_dims, 3)
        self.can_bus_mlp = nn.Sequential(
            nn.Linear(18, self.embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims // 2, self.embed_dims),
            nn.ReLU(inplace=True),
        )
        if self.can_bus_norm:
            self.can_bus_mlp.add_module('norm', nn.LayerNorm(self.embed_dims))

    def init_weights(self):
        """Initialize the transformer weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformableAttention3D) or isinstance(m, TemporalSelfAttention) \
                    or isinstance(m, CustomMSDeformableAttention):
                try:
                    m.init_weight()
                except AttributeError:
                    m.init_weights()
        normal_(self.level_embeds)
        normal_(self.cams_embeds)
        xavier_init(self.reference_points, distribution='uniform', bias=0.)
        xavier_init(self.can_bus_mlp, distribution='uniform', bias=0.)

    def get_pv_heatmap(self, bev_heatmap, lidar2img, lidar_h_list, ori_shape, pad_shape):
        bs = len(lidar2img)
        num_cam = self.num_cams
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
        canvas = canvas.unflatten(1,(pv_h,pv_w))

        return canvas

    # TODO apply fp16 to this module cause grad_norm NAN
    # @auto_fp16(apply_to=('mlvl_feats', 'bev_queries', 'prev_bev', 'bev_pos'), out_fp32=True)
    def attn_bev_encode(
            self,
            mlvl_feats,
            bev_queries,
            bev_h,
            bev_w,
            grid_length=[0.512, 0.512],
            bev_pos=None,
            prev_bev=None,
            **kwargs):
        bs = mlvl_feats[0].size(0)
        bev_queries = bev_queries.unsqueeze(1).repeat(1, bs, 1)
        bev_pos = bev_pos.flatten(2).permute(2, 0, 1)

        # obtain rotation angle and shift with ego motion
        delta_x = np.array([each['can_bus'][0]
                           for each in kwargs['img_metas']])
        delta_y = np.array([each['can_bus'][1]
                           for each in kwargs['img_metas']])
        ego_angle = np.array(
            [each['can_bus'][-2] / np.pi * 180 for each in kwargs['img_metas']])
        grid_length_y = grid_length[0]
        grid_length_x = grid_length[1]
        translation_length = np.sqrt(delta_x ** 2 + delta_y ** 2)
        translation_angle = np.arctan2(delta_y, delta_x) / np.pi * 180
        bev_angle = ego_angle - translation_angle
        shift_y = translation_length * \
            np.cos(bev_angle / 180 * np.pi) / grid_length_y / bev_h
        shift_x = translation_length * \
            np.sin(bev_angle / 180 * np.pi) / grid_length_x / bev_w
        shift_y = shift_y * self.use_shift
        shift_x = shift_x * self.use_shift
        shift = bev_queries.new_tensor(
            [shift_x, shift_y]).permute(1, 0)  # xy, bs -> bs, xy

        if prev_bev is not None:
            if prev_bev.shape[1] == bev_h * bev_w:
                prev_bev = prev_bev.permute(1, 0, 2)
            if self.rotate_prev_bev:
                for i in range(bs):
                    # num_prev_bev = prev_bev.size(1)
                    rotation_angle = kwargs['img_metas'][i]['can_bus'][-1]
                    tmp_prev_bev = prev_bev[:, i].reshape(
                        bev_h, bev_w, -1).permute(2, 0, 1)
                    tmp_prev_bev = rotate(tmp_prev_bev, rotation_angle,
                                          center=self.rotate_center)
                    tmp_prev_bev = tmp_prev_bev.permute(1, 2, 0).reshape(
                        bev_h * bev_w, 1, -1)
                    prev_bev[:, i] = tmp_prev_bev[:, 0]

        # add can bus signals
        can_bus = bev_queries.new_tensor(
            [each['can_bus'] for each in kwargs['img_metas']])  # [:, :]
        can_bus = self.can_bus_mlp(can_bus)[None, :, :]
        bev_queries = bev_queries + can_bus * self.use_can_bus

        feat_flatten = []
        spatial_shapes = []
        for lvl, feat in enumerate(mlvl_feats):
            bs, num_cam, c, h, w = feat.shape
            spatial_shape = (h, w)
            feat = feat.flatten(3).permute(1, 0, 3, 2)
            if self.use_cams_embeds:
                feat = feat + self.cams_embeds[:, None, None, :].to(feat.dtype)
            feat = feat + self.level_embeds[None,
                                            None, lvl:lvl + 1, :].to(feat.dtype)
            spatial_shapes.append(spatial_shape)
            feat_flatten.append(feat)

        feat_flatten = torch.cat(feat_flatten, 2)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=bev_pos.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        feat_flatten = feat_flatten.permute(
            0, 2, 1, 3)  # (num_cam, H*W, bs, embed_dims)

        ret_dict = self.encoder(
            bev_queries,
            feat_flatten,
            feat_flatten,
            mlvl_feats=mlvl_feats,
            bev_h=bev_h,
            bev_w=bev_w,
            bev_pos=bev_pos,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            prev_bev=prev_bev,
            shift=shift,
            **kwargs
        )
        return ret_dict

    def lss_bev_encode(
            self,
            mlvl_feats,
            prev_bev=None,
            **kwargs):
        # import ipdb;ipdb.set_trace()
        # assert len(mlvl_feats) == 1, 'Currently we only use last single level feat in LSS'
        # import ipdb;ipdb.set_trace()
        images = mlvl_feats[self.feat_down_sample_indice]
        img_metas = kwargs['img_metas']
        encoder_outputdict = self.encoder(images,img_metas)
        bev_embed = encoder_outputdict['bev']
        depth = encoder_outputdict['depth']
        bs, c, _,_ = bev_embed.shape
        bev_embed = bev_embed.view(bs,c,-1).permute(0,2,1).contiguous()
        ret_dict = dict(
            bev=bev_embed,
            depth=depth
        )
        return ret_dict

    def get_bev_features(
            self,
            mlvl_feats,
            lidar_feat,
            bev_queries,
            bev_h,
            bev_w,
            grid_length=[0.512, 0.512],
            bev_pos=None,
            prev_bev=None,
            **kwargs):
        """
        obtain bev features.
        """
        if self.use_attn_bev:
            ret_dict = self.attn_bev_encode(
                mlvl_feats,
                bev_queries,
                bev_h,
                bev_w,
                grid_length=grid_length,
                bev_pos=bev_pos,
                prev_bev=prev_bev,
                **kwargs)
            bev_embed = ret_dict['bev']
            depth = ret_dict['depth']
        else:
            ret_dict = self.lss_bev_encode(
                mlvl_feats,
                prev_bev=prev_bev,
                **kwargs)
            bev_embed = ret_dict['bev']
            depth = ret_dict['depth']
        if lidar_feat is not None:
            bs = mlvl_feats[0].size(0)
            bev_embed = bev_embed.view(bs, bev_h, bev_w, -1).permute(0,3,1,2).contiguous()
            lidar_feat = lidar_feat.permute(0,1,3,2).contiguous() # B C H W
            lidar_feat = nn.functional.interpolate(lidar_feat, size=(bev_h,bev_w), mode='bicubic', align_corners=False)
            fused_bev = self.fuser([bev_embed, lidar_feat])
            fused_bev = fused_bev.flatten(2).permute(0,2,1).contiguous()
            bev_embed = fused_bev
        ret_dict = dict(
            bev=bev_embed,
            depth=depth
        )
        return ret_dict

    def format_feats(self, mlvl_feats):
        bs = mlvl_feats[0].size(0)

        feat_flatten = []
        spatial_shapes = []
        for lvl, feat in enumerate(mlvl_feats):
            bs, num_cam, c, h, w = feat.shape
            spatial_shape = (h, w)
            feat = feat.flatten(3).permute(1, 0, 3, 2)
            if self.use_cams_embeds:
                feat = feat + self.cams_embeds[:, None, None, :].to(feat.dtype)
            feat = feat + self.level_embeds[None,
                                            None, lvl:lvl + 1, :].to(feat.dtype)
            spatial_shapes.append(spatial_shape)
            feat_flatten.append(feat)

        feat_flatten = torch.cat(feat_flatten, 2)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=feat.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        feat_flatten = feat_flatten.permute(
            0, 2, 1, 3)  # (num_cam, H*W, bs, embed_dims)
        return feat_flatten, spatial_shapes, level_start_index
    # TODO apply fp16 to this module cause grad_norm NAN
    # @auto_fp16(apply_to=('mlvl_feats', 'bev_queries', 'object_query_embed', 'prev_bev', 'bev_pos'))
    def forward(self,
                mlvl_feats,
                lidar_feat,
                bev_queries,
                object_query_embed,
                bev_h,
                bev_w,
                grid_length=[0.512, 0.512],
                bev_pos=None,
                reg_branches=None,
                cls_branches=None,
                prev_bev=None,
                **kwargs):
        """Forward function for `Detr3DTransformer`.
        Args:
            mlvl_feats (list(Tensor)): Input queries from
                different level. Each element has shape
                [bs, num_cams, embed_dims, h, w].
            bev_queries (Tensor): (bev_h*bev_w, c)
            bev_pos (Tensor): (bs, embed_dims, bev_h, bev_w)
            object_query_embed (Tensor): The query embedding for decoder,
                with shape [num_query, c].
            reg_branches (obj:`nn.ModuleList`): Regression heads for
                feature maps from each decoder layer. Only would
                be passed when `with_box_refine` is True. Default to None.
        Returns:
            tuple[Tensor]: results of decoder containing the following tensor.
                - bev_embed: BEV features
                - inter_states: Outputs from decoder. If
                    return_intermediate_dec is True output has shape \
                      (num_dec_layers, bs, num_query, embed_dims), else has \
                      shape (1, bs, num_query, embed_dims).
                - init_reference_out: The initial value of reference \
                    points, has shape (bs, num_queries, 4).
                - inter_references_out: The internal value of reference \
                    points in decoder, has shape \
                    (num_dec_layers, bs,num_query, embed_dims)
                - enc_outputs_class: The classification score of \
                    proposals generated from \
                    encoder's feature maps, has shape \
                    (batch, h*w, num_classes). \
                    Only would be returned when `as_two_stage` is True, \
                    otherwise None.
                - enc_outputs_coord_unact: The regression results \
                    generated from encoder's feature maps., has shape \
                    (batch, h*w, 4). Only would \
                    be returned when `as_two_stage` is True, \
                    otherwise None.
        """

        ouput_dic = self.get_bev_features(
            mlvl_feats,
            lidar_feat,
            bev_queries,
            bev_h,
            bev_w,
            grid_length=grid_length,
            bev_pos=bev_pos,
            prev_bev=prev_bev,
            **kwargs)  # bev_embed shape: bs, bev_h*bev_w, embed_dims
        bev_embed = ouput_dic['bev']
        depth = ouput_dic['depth']
        bs = mlvl_feats[0].size(0)
        query_pos, query = torch.split(
            object_query_embed, self.embed_dims, dim=1)
        query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)
        query = query.unsqueeze(0).expand(bs, -1, -1)



        bev_embed = bev_embed.permute(1, 0, 2)

        feat_flatten, feat_spatial_shapes, feat_level_start_index \
            = self.format_feats(mlvl_feats)

        #
        lidar2img_list = []
        lidar_h_list = []
        for meta in kwargs['img_metas']:
            lidar2img_list.append(meta['lidar2img'])
            lidar_h_list.append((meta['lidar2global'][2,-1]) if 'lidar2global' in meta.keys() else 0)
        pad_shape = meta['pad_shape'][0]
        ori_shape = meta['ori_shape'][0]

        # bev_embeds = value
        bev_embed_value = bev_embed.permute(1,2,0)
        bev_embed_value = bev_embed_value.unflatten(-1, (self.bev_H, self.bev_W))
        kp_embeds = self.bev2kp(bev_embed_value)

        # kp supervision branch
        bev_heatmap = self.kp_layer1(kp_embeds)

        pv_heatmap = self.get_pv_heatmap(bev_heatmap, lidar2img_list, lidar_h_list, ori_shape, pad_shape)
        pv_heatmap = self.kp_layer2(pv_heatmap.permute(0,3,1,2))
        pv_heatmap = self.pv_fuse(mlvl_feats[0], pv_heatmap)

        # bev kp mask
        upsample = nn.Upsample(size=bev_embed_value.shape[-2:], mode='bilinear')
        bev_kp_mask = upsample(kp_embeds)
        value = self.enh(torch.cat((bev_kp_mask,bev_embed_value),1))
        value = value.flatten(-2,-1).permute(2,0,1)

        # heatmap to query
        pv_heatmap_filt = self.down(pv_heatmap).view(bs,self.num_cams,self.embed_dims,-1).permute(0,2,1,3)
        # TODO: decay
        decay = 0.1
        pv_contrib = decay * self.filter(pv_heatmap_filt.flatten(-2, -1).permute(0, 2, 1))
        if self.training:
            pv_contrib = pv_contrib.repeat(1, (1 + self.k_one2many), 1)
        query_pos = query_pos + pv_contrib


        reference_points = self.reference_points(query_pos)
        reference_points = reference_points.sigmoid()
        init_reference_out = reference_points


        query = query.permute(1, 0, 2)
        query_pos = query_pos.permute(1, 0, 2)

        inter_states, inter_references = self.decoder(
            query=query,
            key=None,
            value=value,
            query_pos=query_pos,
            # pv_feats=mlvl_feats[0],
            reference_points=reference_points,
            reg_branches=reg_branches,
            cls_branches=cls_branches,
            spatial_shapes=torch.tensor([[bev_h, bev_w]], device=query.device),
            level_start_index=torch.tensor([0], device=query.device),
            mlvl_feats=mlvl_feats,
            feat_flatten=feat_flatten,
            feat_spatial_shapes=feat_spatial_shapes,
            feat_level_start_index=feat_level_start_index,
            **kwargs)

        inter_references_out = inter_references

        return bev_embed, depth, inter_states, init_reference_out, inter_references_out, pv_heatmap.sigmoid()

@TRANSFORMER.register_module()
class OursTransformerInsPts_abl(BaseModule):
    """Implements the Detr3D transformer.
    Args:
        as_two_stage (bool): Generate query from encoder features.
            Default: False.
        num_feature_levels (int): Number of feature maps from FPN:
            Default: 4.
        two_stage_num_proposals (int): Number of proposals when set
            `as_two_stage` as True. Default: 300.
    """

    def __init__(self,
                 bev_H,
                 bev_W,
                 pv_H,
                 pv_W,
                 num_vec_one2one,
                 num_vec_one2many,
                 k_one2many,
                 num_classes,
                 num_pts_per_vec,  # one bbox
                 pc_range,
                 pv_down_scale,
                 num_feature_levels=4,
                 num_cams=6,
                 z_cfg=dict(
                    pred_z_flag=False,
                    gt_z_flag=False,
                 ),
                 two_stage_num_proposals=300,
                 fuser=None,
                 encoder=None,
                 decoder=None,
                 embed_dims=256,
                 rotate_prev_bev=True,
                 use_shift=True,
                 use_can_bus=True,
                 can_bus_norm=True,
                 use_cams_embeds=True,
                 rotate_center=[100, 100],
                 modality='vision',
                 feat_down_sample_indice=-1,
                 **kwargs):
        super(OursTransformerInsPts_abl, self).__init__(**kwargs)
        if modality == 'fusion':
            self.fuser = build_fuser(fuser) #TODO
        # self.use_attn_bev = encoder['type'] == 'BEVFormerEncoder'
        self.use_attn_bev = 'BEVFormerEncoder' in encoder['type']
        self.encoder = build_transformer_layer_sequence(encoder)
        self.decoder = build_transformer_layer_sequence(decoder)
        self.embed_dims = embed_dims
        self.num_feature_levels = num_feature_levels
        self.num_cams = num_cams
        self.fp16_enabled = False

        self.rotate_prev_bev = rotate_prev_bev
        self.use_shift = use_shift
        self.use_can_bus = use_can_bus
        self.can_bus_norm = can_bus_norm
        self.use_cams_embeds = use_cams_embeds

        self.two_stage_num_proposals = two_stage_num_proposals
        self.z_cfg=z_cfg
        self.init_layers()
        self.rotate_center = rotate_center
        self.feat_down_sample_indice = feat_down_sample_indice
        self.num_vec_one2one=num_vec_one2one
        self.k_one2many = k_one2many
        self.num_pts_per_vec = num_pts_per_vec

        # pv fuse
        self.bev_H = bev_H
        self.bev_W = bev_W
        self.embed_dims = embed_dims
        self.pc_range = pc_range
        self.down_scale = pv_down_scale  # pv down scale
        self.num_classes = num_classes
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

        # prepare project to pv
        self.kp_layer1 = nn.Sequential(
            nn.Conv2d(embed_dims, self.num_classes, 3, stride=1, padding=1),
            nn.BatchNorm2d(self.num_classes),
            nn.ReLU(True),
        )
        self.kp_layer2 = nn.Sequential(
            nn.Conv2d(self.num_classes, self.num_classes, 3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(self.num_classes, self.num_classes, 3, stride=1, padding=1),
        )
        #
        self.pv_layer = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(embed_dims, self.num_classes, kernel_size=3, stride=1, padding=1),
        )

        # pv heatmap to query
        self.down = (nn.Sequential(
            nn.Conv2d(self.num_classes, embed_dims, 3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
        ))
        # self.para = nn.Linear(self.num_cams*(bev_W//4)*(bev_H//4), (num_vec_one2one+num_vec_one2many)*num_pts_per_vec )
        # self.filter = nn.Parameter(torch.FloatTensor(self.num_cams*(pv_W//pv_down_scale//8)*(pv_H//pv_down_scale//8),
        #                                              (num_vec_one2one+num_vec_one2many)*num_pts_per_vec ),
        #                            requires_grad=True)
        conv_in = self.num_cams * (pv_W // pv_down_scale // 8) * (pv_H // pv_down_scale // 8)
        conv_out = num_vec_one2one * num_pts_per_vec
        self.filter = nn.Conv1d(conv_in, conv_out,1)

        self.enh = nn.Conv2d(self.embed_dims*2, self.embed_dims, 1)

        # iam
        self.num_vec = num_vec_one2one + num_vec_one2many
        # self.cls_score = nn.Linear(embed_dims, num_classes)
        self.iam_linear = nn.Sequential(
            # nn.Linear(embed_dims, embed_dims),
            # nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
        )
        self.inst_linear = nn.Sequential(
            nn.Linear(num_cams * int(num_vec_one2one *0.3), num_cams * num_vec_one2one),
            nn.ReLU(),
            nn.Linear(num_cams * num_vec_one2one, self.num_vec),
        )
        self.ins_conv = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims//2, kernel_size=3, stride=1, padding=1,  bias=False),
            nn.BatchNorm2d(embed_dims//2),
            nn.ReLU(True),
            nn.Conv2d(embed_dims//2, int(num_vec_one2one*0.3), kernel_size=1, padding=0),
        )
        # # xavier_init(self.inst_linear,distribution='uniform',bias=0.)
        # normal_init(self.inst_linear,std=0.01)
        # init.normal_(self.objectness.weight,std=0.01)
        # normal_init(self.iam_linear,std=0.01)

    def pv_fuse(self, pv_feats, pv_heatmap, ):
        pv_feats = pv_feats.flatten(0, 1)
        pv_feats_ = self.pv_layer(pv_feats)
        upsample = nn.Upsample(size=pv_heatmap.shape[-2:], mode='bilinear')
        pv_fused = pv_heatmap + upsample(pv_feats_)
        return pv_fused

    def init_layers(self):
        """Initialize layers of the Detr3DTransformer."""
        self.level_embeds = nn.Parameter(torch.Tensor(
            self.num_feature_levels, self.embed_dims))
        self.cams_embeds = nn.Parameter(
            torch.Tensor(self.num_cams, self.embed_dims))
        self.reference_points = nn.Linear(self.embed_dims, 2) if not self.z_cfg['gt_z_flag'] \
                            else nn.Linear(self.embed_dims, 3)
        self.can_bus_mlp = nn.Sequential(
            nn.Linear(18, self.embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims // 2, self.embed_dims),
            nn.ReLU(inplace=True),
        )
        if self.can_bus_norm:
            self.can_bus_mlp.add_module('norm', nn.LayerNorm(self.embed_dims))

    def init_weights(self):
        """Initialize the transformer weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformableAttention3D) or isinstance(m, TemporalSelfAttention) \
                    or isinstance(m, CustomMSDeformableAttention):
                try:
                    m.init_weight()
                except AttributeError:
                    m.init_weights()
        normal_(self.level_embeds)
        normal_(self.cams_embeds)
        xavier_init(self.reference_points, distribution='uniform', bias=0.)
        xavier_init(self.can_bus_mlp, distribution='uniform', bias=0.)

    def get_pv_heatmap(self, bev_heatmap, lidar2img, lidar_h_list, ori_shape, pad_shape):
        bs = len(lidar2img)
        num_cam = self.num_cams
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
        canvas = canvas.unflatten(1,(pv_h,pv_w))

        return canvas

    # TODO apply fp16 to this module cause grad_norm NAN
    # @auto_fp16(apply_to=('mlvl_feats', 'bev_queries', 'prev_bev', 'bev_pos'), out_fp32=True)
    def attn_bev_encode(
            self,
            mlvl_feats,
            bev_queries,
            bev_h,
            bev_w,
            grid_length=[0.512, 0.512],
            bev_pos=None,
            prev_bev=None,
            **kwargs):
        bs = mlvl_feats[0].size(0)
        bev_queries = bev_queries.unsqueeze(1).repeat(1, bs, 1)
        bev_pos = bev_pos.flatten(2).permute(2, 0, 1)

        # obtain rotation angle and shift with ego motion
        delta_x = np.array([each['can_bus'][0]
                           for each in kwargs['img_metas']])
        delta_y = np.array([each['can_bus'][1]
                           for each in kwargs['img_metas']])
        ego_angle = np.array(
            [each['can_bus'][-2] / np.pi * 180 for each in kwargs['img_metas']])
        grid_length_y = grid_length[0]
        grid_length_x = grid_length[1]
        translation_length = np.sqrt(delta_x ** 2 + delta_y ** 2)
        translation_angle = np.arctan2(delta_y, delta_x) / np.pi * 180
        bev_angle = ego_angle - translation_angle
        shift_y = translation_length * \
            np.cos(bev_angle / 180 * np.pi) / grid_length_y / bev_h
        shift_x = translation_length * \
            np.sin(bev_angle / 180 * np.pi) / grid_length_x / bev_w
        shift_y = shift_y * self.use_shift
        shift_x = shift_x * self.use_shift
        shift = bev_queries.new_tensor(
            [shift_x, shift_y]).permute(1, 0)  # xy, bs -> bs, xy

        if prev_bev is not None:
            if prev_bev.shape[1] == bev_h * bev_w:
                prev_bev = prev_bev.permute(1, 0, 2)
            if self.rotate_prev_bev:
                for i in range(bs):
                    # num_prev_bev = prev_bev.size(1)
                    rotation_angle = kwargs['img_metas'][i]['can_bus'][-1]
                    tmp_prev_bev = prev_bev[:, i].reshape(
                        bev_h, bev_w, -1).permute(2, 0, 1)
                    tmp_prev_bev = rotate(tmp_prev_bev, rotation_angle,
                                          center=self.rotate_center)
                    tmp_prev_bev = tmp_prev_bev.permute(1, 2, 0).reshape(
                        bev_h * bev_w, 1, -1)
                    prev_bev[:, i] = tmp_prev_bev[:, 0]

        # add can bus signals
        can_bus = bev_queries.new_tensor(
            [each['can_bus'] for each in kwargs['img_metas']])  # [:, :]
        can_bus = self.can_bus_mlp(can_bus)[None, :, :]
        bev_queries = bev_queries + can_bus * self.use_can_bus

        feat_flatten = []
        spatial_shapes = []
        for lvl, feat in enumerate(mlvl_feats):
            bs, num_cam, c, h, w = feat.shape
            spatial_shape = (h, w)
            feat = feat.flatten(3).permute(1, 0, 3, 2)
            if self.use_cams_embeds:
                feat = feat + self.cams_embeds[:, None, None, :].to(feat.dtype)
            feat = feat + self.level_embeds[None,
                                            None, lvl:lvl + 1, :].to(feat.dtype)
            spatial_shapes.append(spatial_shape)
            feat_flatten.append(feat)

        feat_flatten = torch.cat(feat_flatten, 2)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=bev_pos.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        feat_flatten = feat_flatten.permute(
            0, 2, 1, 3)  # (num_cam, H*W, bs, embed_dims)

        ret_dict = self.encoder(
            bev_queries,
            feat_flatten,
            feat_flatten,
            mlvl_feats=mlvl_feats,
            bev_h=bev_h,
            bev_w=bev_w,
            bev_pos=bev_pos,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            prev_bev=prev_bev,
            shift=shift,
            **kwargs
        )
        return ret_dict

    def lss_bev_encode(
            self,
            mlvl_feats,
            prev_bev=None,
            **kwargs):
        # import ipdb;ipdb.set_trace()
        # assert len(mlvl_feats) == 1, 'Currently we only use last single level feat in LSS'
        # import ipdb;ipdb.set_trace()
        images = mlvl_feats[self.feat_down_sample_indice]
        img_metas = kwargs['img_metas']
        encoder_outputdict = self.encoder(images,img_metas)
        bev_embed = encoder_outputdict['bev']
        depth = encoder_outputdict['depth']
        bs, c, _,_ = bev_embed.shape
        bev_embed = bev_embed.view(bs,c,-1).permute(0,2,1).contiguous()
        ret_dict = dict(
            bev=bev_embed,
            depth=depth
        )
        return ret_dict

    def get_bev_features(
            self,
            mlvl_feats,
            lidar_feat,
            bev_queries,
            bev_h,
            bev_w,
            grid_length=[0.512, 0.512],
            bev_pos=None,
            prev_bev=None,
            **kwargs):
        """
        obtain bev features.
        """
        if self.use_attn_bev:
            ret_dict = self.attn_bev_encode(
                mlvl_feats,
                bev_queries,
                bev_h,
                bev_w,
                grid_length=grid_length,
                bev_pos=bev_pos,
                prev_bev=prev_bev,
                **kwargs)
            bev_embed = ret_dict['bev']
            depth = ret_dict['depth']
        else:
            ret_dict = self.lss_bev_encode(
                mlvl_feats,
                prev_bev=prev_bev,
                **kwargs)
            bev_embed = ret_dict['bev']
            depth = ret_dict['depth']
        if lidar_feat is not None:
            bs = mlvl_feats[0].size(0)
            bev_embed = bev_embed.view(bs, bev_h, bev_w, -1).permute(0,3,1,2).contiguous()
            lidar_feat = lidar_feat.permute(0,1,3,2).contiguous() # B C H W
            lidar_feat = nn.functional.interpolate(lidar_feat, size=(bev_h,bev_w), mode='bicubic', align_corners=False)
            fused_bev = self.fuser([bev_embed, lidar_feat])
            fused_bev = fused_bev.flatten(2).permute(0,2,1).contiguous()
            bev_embed = fused_bev
        ret_dict = dict(
            bev=bev_embed,
            depth=depth
        )
        return ret_dict

    def format_feats(self, mlvl_feats):
        bs = mlvl_feats[0].size(0)

        feat_flatten = []
        spatial_shapes = []
        for lvl, feat in enumerate(mlvl_feats):
            bs, num_cam, c, h, w = feat.shape
            spatial_shape = (h, w)
            feat = feat.flatten(3).permute(1, 0, 3, 2)
            if self.use_cams_embeds:
                feat = feat + self.cams_embeds[:, None, None, :].to(feat.dtype)
            feat = feat + self.level_embeds[None,
                                            None, lvl:lvl + 1, :].to(feat.dtype)
            spatial_shapes.append(spatial_shape)
            feat_flatten.append(feat)

        feat_flatten = torch.cat(feat_flatten, 2)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=feat.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        feat_flatten = feat_flatten.permute(
            0, 2, 1, 3)  # (num_cam, H*W, bs, embed_dims)
        return feat_flatten, spatial_shapes, level_start_index
    # TODO apply fp16 to this module cause grad_norm NAN
    # @auto_fp16(apply_to=('mlvl_feats', 'bev_queries', 'object_query_embed', 'prev_bev', 'bev_pos'))
    def forward(self,
                mlvl_feats,
                lidar_feat,
                bev_queries,
                object_query_embed,
                bev_h,
                bev_w,
                grid_length=[0.512, 0.512],
                bev_pos=None,
                reg_branches=None,
                cls_branches=None,
                prev_bev=None,
                **kwargs):
        """Forward function for `Detr3DTransformer`.
        Args:
            mlvl_feats (list(Tensor)): Input queries from
                different level. Each element has shape
                [bs, num_cams, embed_dims, h, w].
            bev_queries (Tensor): (bev_h*bev_w, c)
            bev_pos (Tensor): (bs, embed_dims, bev_h, bev_w)
            object_query_embed (Tensor): The query embedding for decoder,
                with shape [num_query, c].
            reg_branches (obj:`nn.ModuleList`): Regression heads for
                feature maps from each decoder layer. Only would
                be passed when `with_box_refine` is True. Default to None.
        Returns:
            tuple[Tensor]: results of decoder containing the following tensor.
                - bev_embed: BEV features
                - inter_states: Outputs from decoder. If
                    return_intermediate_dec is True output has shape \
                      (num_dec_layers, bs, num_query, embed_dims), else has \
                      shape (1, bs, num_query, embed_dims).
                - init_reference_out: The initial value of reference \
                    points, has shape (bs, num_queries, 4).
                - inter_references_out: The internal value of reference \
                    points in decoder, has shape \
                    (num_dec_layers, bs,num_query, embed_dims)
                - enc_outputs_class: The classification score of \
                    proposals generated from \
                    encoder's feature maps, has shape \
                    (batch, h*w, num_classes). \
                    Only would be returned when `as_two_stage` is True, \
                    otherwise None.
                - enc_outputs_coord_unact: The regression results \
                    generated from encoder's feature maps., has shape \
                    (batch, h*w, 4). Only would \
                    be returned when `as_two_stage` is True, \
                    otherwise None.
        """

        ouput_dic = self.get_bev_features(
            mlvl_feats,
            lidar_feat,
            bev_queries,
            bev_h,
            bev_w,
            grid_length=grid_length,
            bev_pos=bev_pos,
            prev_bev=prev_bev,
            **kwargs)  # bev_embed shape: bs, bev_h*bev_w, embed_dims
        bev_embed = ouput_dic['bev']
        depth = ouput_dic['depth']
        bs = mlvl_feats[0].size(0)
        query_pos, query = torch.split(
            object_query_embed, self.embed_dims, dim=1)
        query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)
        query = query.unsqueeze(0).expand(bs, -1, -1)

        bev_embed = bev_embed.permute(1, 0, 2)

        feat_flatten, feat_spatial_shapes, feat_level_start_index \
            = self.format_feats(mlvl_feats)

        #
        lidar2img_list = []
        lidar_h_list = []
        for meta in kwargs['img_metas']:
            lidar2img_list.append(meta['lidar2img'])
            lidar_h_list.append((meta['lidar2global'][2,-1]) if 'lidar2global' in meta.keys() else 0)
        pad_shape = meta['pad_shape'][0]
        ori_shape = meta['ori_shape'][0]

        # bev instance branch
        pv_feats=mlvl_feats[0].flatten(0,1)
        iam = self.ins_conv(pv_feats).sigmoid()
        iam_prob = iam.flatten(-2, -1)
        normalizer = iam_prob.sum(-1).clamp(min=1e-6)
        iam_prob_norm_hw = iam_prob / normalizer[:, :, None]
        # bev_embed_ = F.interpolate(bev_embed_value,scale_factor=1/4,mode='bilinear')
        view_inst_feats = torch.bmm(
            iam_prob_norm_hw,
            pv_feats.view(pv_feats.shape[0], pv_feats.shape[1], -1).permute(0, 2, 1))

        # bev_instlogits = self.cls_score(view_inst_feats)
        view_inst_feats_ = self.inst_linear(view_inst_feats.unflatten(0,(bs,-1)).flatten(1,2).permute(0, 2, 1)).permute(0, 2, 1)
        query_ins_ = self.iam_linear(view_inst_feats_)
        q_decay = 0.1
        if self.training:
            query_ins = query_ins_
        else:
            query_ins = query_ins_[:,:self.num_vec_one2one,:]
        query_ins = query_ins.unsqueeze(2).repeat(1, 1, 20, 1).flatten(1, 2)
        query = query + q_decay * query_ins
        # query_pos = query_pos + q_decay * query_ins

        # bev_embeds = value
        bev_embed_value = bev_embed.permute(1,2,0)
        bev_embed_value = bev_embed_value.unflatten(-1, (self.bev_H, self.bev_W))
        kp_embeds = self.bev2kp(bev_embed_value)

        # heatmap pts branch
        bev_heatmap = self.kp_layer1(kp_embeds)
        pv_heatmap = self.get_pv_heatmap(bev_heatmap, lidar2img_list, lidar_h_list, ori_shape, pad_shape)
        pv_heatmap = self.kp_layer2(pv_heatmap.permute(0,3,1,2))
        pv_heatmap = self.pv_fuse(mlvl_feats[0], pv_heatmap)

        # bev kp mask
        upsample = nn.Upsample(size=bev_embed_value.shape[-2:], mode='bilinear')
        bev_kp_mask = upsample(kp_embeds)
        value = self.enh(torch.cat((bev_kp_mask,bev_embed_value),1))
        value = value.flatten(-2,-1).permute(2,0,1)

        # heatmap to query
        pv_heatmap_filt = self.down(pv_heatmap).view(bs,self.num_cams,self.embed_dims,-1).permute(0,2,1,3)
        # TODO: decay
        decay = 0.1
        pv_contrib = decay * self.filter(pv_heatmap_filt.flatten(-2, -1).permute(0, 2, 1))
        if self.training:
            pv_contrib = pv_contrib.repeat(1, (1 + self.k_one2many), 1)
        query_pos = query_pos + pv_contrib

        reference_points = self.reference_points(query_pos)
        reference_points = reference_points.sigmoid()
        init_reference_out = reference_points

        query = query.permute(1, 0, 2)
        query_pos = query_pos.permute(1, 0, 2)

        inter_states, inter_references = self.decoder(
            query=query,
            key=None,
            value=value,
            query_pos=query_pos,
            # pv_feats=mlvl_feats[0],
            reference_points=reference_points,
            reg_branches=reg_branches,
            cls_branches=cls_branches,
            spatial_shapes=torch.tensor([[bev_h, bev_w]], device=query.device),
            level_start_index=torch.tensor([0], device=query.device),
            mlvl_feats=mlvl_feats,
            feat_flatten=feat_flatten,
            feat_spatial_shapes=feat_spatial_shapes,
            feat_level_start_index=feat_level_start_index,
            **kwargs)

        inter_references_out = inter_references

        return bev_embed, depth, inter_states, init_reference_out, inter_references_out, \
               pv_heatmap.sigmoid() # , bev_inst_dict

@TRANSFORMER.register_module()
class OursTransformerInsPts2(BaseModule):
    """Implements the Detr3D transformer.
    Args:
        as_two_stage (bool): Generate query from encoder features.
            Default: False.
        num_feature_levels (int): Number of feature maps from FPN:
            Default: 4.
        two_stage_num_proposals (int): Number of proposals when set
            `as_two_stage` as True. Default: 300.
    """

    def __init__(self,
                 bev_H,
                 bev_W,
                 pv_H,
                 pv_W,
                 num_vec_one2one,
                 num_vec_one2many,
                 k_one2many,
                 num_classes,
                 num_pts_per_vec,  # one bbox
                 pc_range,
                 pv_down_scale,
                 num_feature_levels=4,
                 num_cams=6,
                 z_cfg=dict(
                    pred_z_flag=False,
                    gt_z_flag=False,
                 ),
                 two_stage_num_proposals=300,
                 fuser=None,
                 encoder=None,
                 decoder=None,
                 embed_dims=256,
                 rotate_prev_bev=True,
                 use_shift=True,
                 use_can_bus=True,
                 can_bus_norm=True,
                 use_cams_embeds=True,
                 rotate_center=[100, 100],
                 modality='vision',
                 feat_down_sample_indice=-1,
                 **kwargs):
        super(OursTransformerInsPts2, self).__init__(**kwargs)
        if modality == 'fusion':
            self.fuser = build_fuser(fuser) #TODO
        # self.use_attn_bev = encoder['type'] == 'BEVFormerEncoder'
        self.use_attn_bev = 'BEVFormerEncoder' in encoder['type']
        self.encoder = build_transformer_layer_sequence(encoder)
        self.decoder = build_transformer_layer_sequence(decoder)
        self.embed_dims = embed_dims
        self.num_feature_levels = num_feature_levels
        self.num_cams = num_cams
        self.fp16_enabled = False

        self.rotate_prev_bev = rotate_prev_bev
        self.use_shift = use_shift
        self.use_can_bus = use_can_bus
        self.can_bus_norm = can_bus_norm
        self.use_cams_embeds = use_cams_embeds

        self.two_stage_num_proposals = two_stage_num_proposals
        self.z_cfg=z_cfg
        self.init_layers()
        self.rotate_center = rotate_center
        self.feat_down_sample_indice = feat_down_sample_indice
        self.num_vec_one2one=num_vec_one2one
        self.k_one2many = k_one2many
        self.num_pts_per_vec = num_pts_per_vec

        # pv fuse
        self.bev_H = bev_H
        self.bev_W = bev_W
        self.embed_dims = embed_dims
        self.pc_range = pc_range
        self.down_scale = pv_down_scale  # pv down scale
        self.num_classes = num_classes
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

        # prepare project to pv
        self.kp_layer1 = nn.Sequential(
            nn.Conv2d(embed_dims, self.num_classes, 3, stride=1, padding=1),
            nn.BatchNorm2d(self.num_classes),
            nn.ReLU(True),
        )
        self.kp_layer2 = nn.Sequential(
            nn.Conv2d(self.num_classes, self.num_classes, 3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(self.num_classes, self.num_classes, 3, stride=1, padding=1),
        )
        #
        self.pv_layer = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(embed_dims, self.num_classes, kernel_size=3, stride=1, padding=1),
        )

        # pv heatmap to query
        self.down = (nn.Sequential(
            nn.Conv2d(self.num_classes, embed_dims, 3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
            nn.Conv2d(embed_dims, embed_dims, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims),
            nn.ReLU(True),
        ))
        # self.para = nn.Linear(self.num_cams*(bev_W//4)*(bev_H//4), (num_vec_one2one+num_vec_one2many)*num_pts_per_vec )
        # self.filter = nn.Parameter(torch.FloatTensor(self.num_cams*(pv_W//pv_down_scale//8)*(pv_H//pv_down_scale//8),
        #                                              (num_vec_one2one+num_vec_one2many)*num_pts_per_vec ),
        #                            requires_grad=True)
        conv_in = self.num_cams * (pv_W // pv_down_scale // 8) * (pv_H // pv_down_scale // 8)
        conv_out = num_vec_one2one * num_pts_per_vec
        self.filter = nn.Conv1d(conv_in, conv_out,1)

        self.enh = nn.Conv2d(self.embed_dims*2, self.embed_dims, 1)

        # iam
        self.num_vec = num_vec_one2one + num_vec_one2many
        # self.cls_score = nn.Linear(embed_dims, num_classes)
        self.iam_linear = nn.Sequential(
            # nn.Linear(embed_dims, embed_dims),
            # nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
        )
        self.inst_linear = nn.Sequential(
            nn.Linear(num_cams * num_vec_one2one // 2, num_cams * num_vec_one2one),
            nn.ReLU(),
            nn.Linear(num_cams * num_vec_one2one, self.num_vec),
        )
        self.ins_conv = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims//2, kernel_size=3, stride=1, padding=1,  bias=False),
            nn.BatchNorm2d(embed_dims//2),
            nn.ReLU(True),
            nn.Conv2d(embed_dims//2, num_vec_one2one//2, kernel_size=1, padding=0),
        )
        # # xavier_init(self.inst_linear,distribution='uniform',bias=0.)
        # normal_init(self.inst_linear,std=0.01)
        # init.normal_(self.objectness.weight,std=0.01)
        # normal_init(self.iam_linear,std=0.01)

    def pv_fuse(self, pv_feats, pv_heatmap, ):
        pv_feats = pv_feats.flatten(0, 1)
        pv_feats_ = self.pv_layer(pv_feats)
        upsample = nn.Upsample(size=pv_heatmap.shape[-2:], mode='bilinear')
        pv_fused = pv_heatmap + upsample(pv_feats_)
        return pv_fused

    def init_layers(self):
        """Initialize layers of the Detr3DTransformer."""
        self.level_embeds = nn.Parameter(torch.Tensor(
            self.num_feature_levels, self.embed_dims))
        self.cams_embeds = nn.Parameter(
            torch.Tensor(self.num_cams, self.embed_dims))
        self.reference_points = nn.Linear(self.embed_dims, 2) if not self.z_cfg['gt_z_flag'] \
                            else nn.Linear(self.embed_dims, 3)
        self.can_bus_mlp = nn.Sequential(
            nn.Linear(18, self.embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims // 2, self.embed_dims),
            nn.ReLU(inplace=True),
        )
        if self.can_bus_norm:
            self.can_bus_mlp.add_module('norm', nn.LayerNorm(self.embed_dims))

    def init_weights(self):
        """Initialize the transformer weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformableAttention3D) or isinstance(m, TemporalSelfAttention) \
                    or isinstance(m, CustomMSDeformableAttention):
                try:
                    m.init_weight()
                except AttributeError:
                    m.init_weights()
        normal_(self.level_embeds)
        normal_(self.cams_embeds)
        xavier_init(self.reference_points, distribution='uniform', bias=0.)
        xavier_init(self.can_bus_mlp, distribution='uniform', bias=0.)

    def get_pv_heatmap(self, bev_heatmap, lidar2img, lidar_h_list, ori_shape, pad_shape):
        bs = len(lidar2img)
        num_cam = self.num_cams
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
        canvas = canvas.unflatten(1,(pv_h,pv_w))

        return canvas

    # TODO apply fp16 to this module cause grad_norm NAN
    # @auto_fp16(apply_to=('mlvl_feats', 'bev_queries', 'prev_bev', 'bev_pos'), out_fp32=True)
    def attn_bev_encode(
            self,
            mlvl_feats,
            bev_queries,
            bev_h,
            bev_w,
            grid_length=[0.512, 0.512],
            bev_pos=None,
            prev_bev=None,
            **kwargs):
        bs = mlvl_feats[0].size(0)
        bev_queries = bev_queries.unsqueeze(1).repeat(1, bs, 1)
        bev_pos = bev_pos.flatten(2).permute(2, 0, 1)

        # obtain rotation angle and shift with ego motion
        delta_x = np.array([each['can_bus'][0]
                           for each in kwargs['img_metas']])
        delta_y = np.array([each['can_bus'][1]
                           for each in kwargs['img_metas']])
        ego_angle = np.array(
            [each['can_bus'][-2] / np.pi * 180 for each in kwargs['img_metas']])
        grid_length_y = grid_length[0]
        grid_length_x = grid_length[1]
        translation_length = np.sqrt(delta_x ** 2 + delta_y ** 2)
        translation_angle = np.arctan2(delta_y, delta_x) / np.pi * 180
        bev_angle = ego_angle - translation_angle
        shift_y = translation_length * \
            np.cos(bev_angle / 180 * np.pi) / grid_length_y / bev_h
        shift_x = translation_length * \
            np.sin(bev_angle / 180 * np.pi) / grid_length_x / bev_w
        shift_y = shift_y * self.use_shift
        shift_x = shift_x * self.use_shift
        shift = bev_queries.new_tensor(
            [shift_x, shift_y]).permute(1, 0)  # xy, bs -> bs, xy

        if prev_bev is not None:
            if prev_bev.shape[1] == bev_h * bev_w:
                prev_bev = prev_bev.permute(1, 0, 2)
            if self.rotate_prev_bev:
                for i in range(bs):
                    # num_prev_bev = prev_bev.size(1)
                    rotation_angle = kwargs['img_metas'][i]['can_bus'][-1]
                    tmp_prev_bev = prev_bev[:, i].reshape(
                        bev_h, bev_w, -1).permute(2, 0, 1)
                    tmp_prev_bev = rotate(tmp_prev_bev, rotation_angle,
                                          center=self.rotate_center)
                    tmp_prev_bev = tmp_prev_bev.permute(1, 2, 0).reshape(
                        bev_h * bev_w, 1, -1)
                    prev_bev[:, i] = tmp_prev_bev[:, 0]

        # add can bus signals
        can_bus = bev_queries.new_tensor(
            [each['can_bus'] for each in kwargs['img_metas']])  # [:, :]
        can_bus = self.can_bus_mlp(can_bus)[None, :, :]
        bev_queries = bev_queries + can_bus * self.use_can_bus

        feat_flatten = []
        spatial_shapes = []
        for lvl, feat in enumerate(mlvl_feats):
            bs, num_cam, c, h, w = feat.shape
            spatial_shape = (h, w)
            feat = feat.flatten(3).permute(1, 0, 3, 2)
            if self.use_cams_embeds:
                feat = feat + self.cams_embeds[:, None, None, :].to(feat.dtype)
            feat = feat + self.level_embeds[None,
                                            None, lvl:lvl + 1, :].to(feat.dtype)
            spatial_shapes.append(spatial_shape)
            feat_flatten.append(feat)

        feat_flatten = torch.cat(feat_flatten, 2)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=bev_pos.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        feat_flatten = feat_flatten.permute(
            0, 2, 1, 3)  # (num_cam, H*W, bs, embed_dims)

        ret_dict = self.encoder(
            bev_queries,
            feat_flatten,
            feat_flatten,
            mlvl_feats=mlvl_feats,
            bev_h=bev_h,
            bev_w=bev_w,
            bev_pos=bev_pos,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            prev_bev=prev_bev,
            shift=shift,
            **kwargs
        )
        return ret_dict

    def lss_bev_encode(
            self,
            mlvl_feats,
            prev_bev=None,
            **kwargs):
        # import ipdb;ipdb.set_trace()
        # assert len(mlvl_feats) == 1, 'Currently we only use last single level feat in LSS'
        # import ipdb;ipdb.set_trace()
        images = mlvl_feats[self.feat_down_sample_indice]
        img_metas = kwargs['img_metas']
        encoder_outputdict = self.encoder(images,img_metas)
        bev_embed = encoder_outputdict['bev']
        depth = encoder_outputdict['depth']
        bs, c, _,_ = bev_embed.shape
        bev_embed = bev_embed.view(bs,c,-1).permute(0,2,1).contiguous()
        ret_dict = dict(
            bev=bev_embed,
            depth=depth
        )
        return ret_dict

    def get_bev_features(
            self,
            mlvl_feats,
            lidar_feat,
            bev_queries,
            bev_h,
            bev_w,
            grid_length=[0.512, 0.512],
            bev_pos=None,
            prev_bev=None,
            **kwargs):
        """
        obtain bev features.
        """
        if self.use_attn_bev:
            ret_dict = self.attn_bev_encode(
                mlvl_feats,
                bev_queries,
                bev_h,
                bev_w,
                grid_length=grid_length,
                bev_pos=bev_pos,
                prev_bev=prev_bev,
                **kwargs)
            bev_embed = ret_dict['bev']
            depth = ret_dict['depth']
        else:
            ret_dict = self.lss_bev_encode(
                mlvl_feats,
                prev_bev=prev_bev,
                **kwargs)
            bev_embed = ret_dict['bev']
            depth = ret_dict['depth']
        if lidar_feat is not None:
            bs = mlvl_feats[0].size(0)
            bev_embed = bev_embed.view(bs, bev_h, bev_w, -1).permute(0,3,1,2).contiguous()
            lidar_feat = lidar_feat.permute(0,1,3,2).contiguous() # B C H W
            lidar_feat = nn.functional.interpolate(lidar_feat, size=(bev_h,bev_w), mode='bicubic', align_corners=False)
            fused_bev = self.fuser([bev_embed, lidar_feat])
            fused_bev = fused_bev.flatten(2).permute(0,2,1).contiguous()
            bev_embed = fused_bev
        ret_dict = dict(
            bev=bev_embed,
            depth=depth
        )
        return ret_dict

    def format_feats(self, mlvl_feats):
        bs = mlvl_feats[0].size(0)

        feat_flatten = []
        spatial_shapes = []
        for lvl, feat in enumerate(mlvl_feats):
            bs, num_cam, c, h, w = feat.shape
            spatial_shape = (h, w)
            feat = feat.flatten(3).permute(1, 0, 3, 2)
            if self.use_cams_embeds:
                feat = feat + self.cams_embeds[:, None, None, :].to(feat.dtype)
            feat = feat + self.level_embeds[None,
                                            None, lvl:lvl + 1, :].to(feat.dtype)
            spatial_shapes.append(spatial_shape)
            feat_flatten.append(feat)

        feat_flatten = torch.cat(feat_flatten, 2)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=feat.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        feat_flatten = feat_flatten.permute(
            0, 2, 1, 3)  # (num_cam, H*W, bs, embed_dims)
        return feat_flatten, spatial_shapes, level_start_index
    # TODO apply fp16 to this module cause grad_norm NAN
    # @auto_fp16(apply_to=('mlvl_feats', 'bev_queries', 'object_query_embed', 'prev_bev', 'bev_pos'))
    def forward(self,
                mlvl_feats,
                lidar_feat,
                bev_queries,
                object_query_embed,
                bev_h,
                bev_w,
                grid_length=[0.512, 0.512],
                bev_pos=None,
                reg_branches=None,
                cls_branches=None,
                prev_bev=None,
                **kwargs):
        """Forward function for `Detr3DTransformer`.
        Args:
            mlvl_feats (list(Tensor)): Input queries from
                different level. Each element has shape
                [bs, num_cams, embed_dims, h, w].
            bev_queries (Tensor): (bev_h*bev_w, c)
            bev_pos (Tensor): (bs, embed_dims, bev_h, bev_w)
            object_query_embed (Tensor): The query embedding for decoder,
                with shape [num_query, c].
            reg_branches (obj:`nn.ModuleList`): Regression heads for
                feature maps from each decoder layer. Only would
                be passed when `with_box_refine` is True. Default to None.
        Returns:
            tuple[Tensor]: results of decoder containing the following tensor.
                - bev_embed: BEV features
                - inter_states: Outputs from decoder. If
                    return_intermediate_dec is True output has shape \
                      (num_dec_layers, bs, num_query, embed_dims), else has \
                      shape (1, bs, num_query, embed_dims).
                - init_reference_out: The initial value of reference \
                    points, has shape (bs, num_queries, 4).
                - inter_references_out: The internal value of reference \
                    points in decoder, has shape \
                    (num_dec_layers, bs,num_query, embed_dims)
                - enc_outputs_class: The classification score of \
                    proposals generated from \
                    encoder's feature maps, has shape \
                    (batch, h*w, num_classes). \
                    Only would be returned when `as_two_stage` is True, \
                    otherwise None.
                - enc_outputs_coord_unact: The regression results \
                    generated from encoder's feature maps., has shape \
                    (batch, h*w, 4). Only would \
                    be returned when `as_two_stage` is True, \
                    otherwise None.
        """

        ouput_dic = self.get_bev_features(
            mlvl_feats,
            lidar_feat,
            bev_queries,
            bev_h,
            bev_w,
            grid_length=grid_length,
            bev_pos=bev_pos,
            prev_bev=prev_bev,
            **kwargs)  # bev_embed shape: bs, bev_h*bev_w, embed_dims
        bev_embed = ouput_dic['bev']
        depth = ouput_dic['depth']
        bs = mlvl_feats[0].size(0)
        query_pos, query = torch.split(
            object_query_embed, self.embed_dims, dim=1)
        query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)
        query = query.unsqueeze(0).expand(bs, -1, -1)

        bev_embed = bev_embed.permute(1, 0, 2)

        feat_flatten, feat_spatial_shapes, feat_level_start_index \
            = self.format_feats(mlvl_feats)

        #
        lidar2img_list = []
        lidar_h_list = []
        for meta in kwargs['img_metas']:
            lidar2img_list.append(meta['lidar2img'])
            lidar_h_list.append((meta['lidar2global'][2,-1]) if 'lidar2global' in meta.keys() else 0)
        pad_shape = meta['pad_shape'][0]
        ori_shape = meta['ori_shape'][0]

        # bev instance branch
        pv_feats=mlvl_feats[0].flatten(0,1)
        iam = self.ins_conv(pv_feats).sigmoid()
        iam_prob = iam.flatten(-2, -1)
        normalizer = iam_prob.sum(-1).clamp(min=1e-6)
        iam_prob_norm_hw = iam_prob / normalizer[:, :, None]
        # bev_embed_ = F.interpolate(bev_embed_value,scale_factor=1/4,mode='bilinear')
        view_inst_feats = torch.bmm(
            iam_prob_norm_hw,
            pv_feats.view(pv_feats.shape[0], pv_feats.shape[1], -1).permute(0, 2, 1))

        # bev_instlogits = self.cls_score(view_inst_feats)
        view_inst_feats_ = self.inst_linear(view_inst_feats.unflatten(0,(bs,-1)).flatten(1,2).permute(0, 2, 1)).permute(0, 2, 1)
        query_ins_ = self.iam_linear(view_inst_feats_)
        q_decay = 0.1
        if self.training:
            query_ins = query_ins_
        else:
            query_ins = query_ins_[:,:self.num_vec_one2one,:]
        query_ins = query_ins.unsqueeze(2).repeat(1, 1, 20, 1).flatten(1, 2)
        query = query + q_decay * query_ins
        # query_pos = query_pos + q_decay * query_ins

        # bev_embeds = value
        bev_embed_value = bev_embed.permute(1,2,0)
        bev_embed_value = bev_embed_value.unflatten(-1, (self.bev_H, self.bev_W))
        kp_embeds = self.bev2kp(bev_embed_value)

        # heatmap pts branch
        bev_heatmap = self.kp_layer1(kp_embeds)
        pv_heatmap = self.get_pv_heatmap(bev_heatmap, lidar2img_list, lidar_h_list, ori_shape, pad_shape)
        pv_heatmap = self.kp_layer2(pv_heatmap.permute(0,3,1,2))
        pv_heatmap = self.pv_fuse(mlvl_feats[0], pv_heatmap)

        # bev kp mask
        upsample = nn.Upsample(size=bev_embed_value.shape[-2:], mode='bilinear')
        bev_kp_mask = upsample(kp_embeds)
        value = self.enh(torch.cat((bev_kp_mask,bev_embed_value),1))
        value = value.flatten(-2,-1).permute(2,0,1)

        # heatmap to query
        pv_heatmap_filt = self.down(pv_heatmap).view(bs,self.num_cams,self.embed_dims,-1).permute(0,2,1,3)
        # TODO: decay
        decay = 0.1
        pv_contrib = decay * self.filter(pv_heatmap_filt.flatten(-2, -1).permute(0, 2, 1))
        if self.training:
            pv_contrib = pv_contrib.repeat(1, (1 + self.k_one2many), 1)
        query_pos = query_pos + pv_contrib

        reference_points = self.reference_points(query_pos)
        reference_points = reference_points.sigmoid()
        init_reference_out = reference_points

        query = query.permute(1, 0, 2)
        query_pos = query_pos.permute(1, 0, 2)

        inter_states, inter_references = self.decoder(
            query=query,
            key=None,
            value=value,
            query_pos=query_pos,
            # pv_feats=mlvl_feats[0],
            reference_points=reference_points,
            reg_branches=reg_branches,
            cls_branches=cls_branches,
            spatial_shapes=torch.tensor([[bev_h, bev_w]], device=query.device),
            level_start_index=torch.tensor([0], device=query.device),
            mlvl_feats=mlvl_feats,
            feat_flatten=feat_flatten,
            feat_spatial_shapes=feat_spatial_shapes,
            feat_level_start_index=feat_level_start_index,
            **kwargs)

        inter_references_out = inter_references

        return bev_embed, depth, inter_states, init_reference_out, inter_references_out, \
               pv_heatmap.sigmoid() # , bev_inst_dict
