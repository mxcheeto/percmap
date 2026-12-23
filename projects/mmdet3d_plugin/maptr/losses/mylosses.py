import torch
from torch import nn as nn
import torch.nn.functional as F
import mmcv
from mmdet.models.builder import LOSSES

@LOSSES.register_module()
class BEVLoss(nn.Module):
    def __init__(self, reduction='mean', loss_weight=1.0, num_interp=100):
        super(BEVLoss, self).__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.num_interp = num_interp

    def forward(self, pred, target, pts_weights, num_vec, real_w, real_h):
        grid_h = 0.5
        grid_w = 0.5
        pred *= pts_weights
        target *= pts_weights

        pred_interp = F.interpolate(pred.permute(0, 2, 1), self.num_interp, mode='linear',
                                       align_corners=True).permute(0, 2, 1)
        target_interp = F.interpolate(target.permute(0, 2, 1), self.num_interp, mode='linear',
                                       align_corners=True).permute(0, 2, 1)

        _, num_pts, num_coords = pred.shape
        pred = pred.view(-1, num_vec, num_pts, num_coords)
        target = target.view(-1, num_vec, num_pts, num_coords)
        num_batch = pred.shape[0]
        pred_interp = pred_interp.contiguous().view(-1, num_vec, self.num_interp, num_coords)
        target_interp = target_interp.contiguous().view(-1, num_vec, self.num_interp, num_coords)

        pred_grid_idx_x = ((pred_interp[..., 0] - (- real_w/2)) // grid_w).clone().type(torch.int)
        pred_grid_idx_x = torch.clamp(pred_grid_idx_x, min=0, max=real_w // grid_w - 1)
        target_grid_idx_x = ((target_interp[..., 0] - (- real_w/2)) // grid_w).clone().type(torch.int)
        target_grid_idx_x = torch.clamp(target_grid_idx_x, min=0, max=real_w // grid_w - 1)
        pred_grid_idx_y = ((pred_interp[..., 1] - (- real_h/2)) // grid_h).clone().type(torch.int)
        pred_grid_idx_y = torch.clamp(pred_grid_idx_y, min=0, max=real_h // grid_h - 1)
        target_grid_idx_y = ((target_interp[..., 1] - (- real_h / 2)) // grid_h).clone().type(torch.int)
        target_grid_idx_y = torch.clamp(target_grid_idx_y, min=0, max=real_h // grid_h - 1)
        target_grid_idx = torch.cat((target_grid_idx_x.unsqueeze(-1), target_grid_idx_y.unsqueeze(-1)), 3)
        pred_grid_idx = torch.cat((pred_grid_idx_x.unsqueeze(-1), pred_grid_idx_y.unsqueeze(-1)), 3)

        target_mask = torch.zeros(num_batch, int(real_w//grid_w), int(real_h//grid_h), device=target.device)
        pred_mask = torch.zeros_like(target_mask)
        for batch_idx in range(num_batch):
            target_idx = target_grid_idx[batch_idx,...].view(-1,num_coords).long()
            target_mask[batch_idx, target_idx[:, 0], target_idx[:, 1]] = 1
            pred_idx = pred_grid_idx[batch_idx, ...].view(-1, num_coords).long()
            pred_mask[batch_idx, pred_idx[:, 0], pred_idx[:, 1]] = 1

        loss = F.binary_cross_entropy(pred_mask, target_mask)
        loss *= self.loss_weight

        return loss

@LOSSES.register_module()
class BEVMultiLoss(nn.Module):
    def __init__(self, reduction='mean', loss_weight=1.0, num_interp=100):
        super(BEVMultiLoss, self).__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.num_interp = num_interp

    def forward(self, pred, cls_scores, target, gt_labels, pts_weights, num_vec, real_w, real_h):
        grid_h = 1
        grid_w = 1
        num_classes = 3

        pred_interp = F.interpolate(pred.permute(0, 2, 1), self.num_interp, mode='linear',
                                       align_corners=True).permute(0, 2, 1)
        target_interp = F.interpolate(target.permute(0, 2, 1), self.num_interp, mode='linear',
                                       align_corners=True).permute(0, 2, 1)

        _, num_pts, num_coords = pred.shape

        cls_scores = cls_scores.sigmoid()
        scores, indexs = cls_scores.view(-1).topk(pred.shape[0])
        pred_labels = indexs % num_classes

        pred = pred.view(-1, num_vec, num_pts, num_coords)
        # pred = pred.view(-1, num_vec, num_pts, num_coords)[pts_weights == 1].view(-1, num_vec, num_pts, num_coords)
        pred_labels = pred_labels.view(-1, num_vec)
        target = target.view(-1, num_vec, num_pts, num_coords)
        # target = target.view(-1, num_vec, num_pts, num_coords)[pts_weights == 1].view(-1, num_vec, num_pts, num_coords)

        gt_labels = gt_labels.view(-1, num_vec)
        num_batch = pred.shape[0]
        pred_interp = pred_interp.contiguous().view(-1, num_vec, self.num_interp, num_coords)
        target_interp = target_interp.contiguous().view(-1, num_vec, self.num_interp, num_coords)

        pred_grid_idx_x = ((pred_interp[..., 0] - (- real_w/2)) // grid_w).clone().type(torch.int)
        pred_grid_idx_x = torch.clamp(pred_grid_idx_x, min=0, max=real_w // grid_w - 1)
        target_grid_idx_x = ((target_interp[..., 0] - (- real_w/2)) // grid_w).clone().type(torch.int)
        target_grid_idx_x = torch.clamp(target_grid_idx_x, min=0, max=real_w // grid_w - 1)
        pred_grid_idx_y = ((pred_interp[..., 1] - (- real_h/2)) // grid_h).clone().type(torch.int)
        pred_grid_idx_y = torch.clamp(pred_grid_idx_y, min=0, max=real_h // grid_h - 1)
        target_grid_idx_y = ((target_interp[..., 1] - (- real_h / 2)) // grid_h).clone().type(torch.int)
        target_grid_idx_y = torch.clamp(target_grid_idx_y, min=0, max=real_h // grid_h - 1)
        target_grid_idx = torch.cat((target_grid_idx_x.unsqueeze(-1), target_grid_idx_y.unsqueeze(-1)), 3)
        pred_grid_idx = torch.cat((pred_grid_idx_x.unsqueeze(-1), pred_grid_idx_y.unsqueeze(-1)), 3)

        target_mask = torch.zeros(num_batch, num_classes, int(real_w//grid_w), int(real_h//grid_h), device=target.device)
        pred_mask = torch.zeros_like(target_mask)
        for batch_idx in range(num_batch):
            for cla_idx in range(num_classes):
                target_idx = target_grid_idx[batch_idx, ...]
                target_idx = target_idx[gt_labels[batch_idx] == cla_idx].view(-1,num_coords).long()
                target_mask[batch_idx, cla_idx, target_idx[:, 0], target_idx[:, 1]] = 1
                pred_idx = pred_grid_idx[batch_idx, ...]
                pred_idx = pred_idx[pred_labels[batch_idx] == cla_idx].view(-1, num_coords).long()
                pred_mask[batch_idx, cla_idx, pred_idx[:, 0], pred_idx[:, 1]] = 1

        loss = F.binary_cross_entropy(pred_mask, target_mask)
        loss *= self.loss_weight

        return loss

@LOSSES.register_module()
class BEVInsLoss(nn.Module):
    def __init__(self, reduction='mean', loss_weight=1.0, num_interp=100):
        super(BEVInsLoss, self).__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.num_interp = num_interp

    def forward(self, pred, cls_scores, target, gt_labels, pts_weights, num_vec, real_w, real_h):
        grid_h = 0.5
        grid_w = 0.5
        num_classes = 3

        _, num_pts, num_coords = pred.shape
        pred = pred.view(-1, num_pts, num_coords)[pts_weights == 1].view(-1, num_pts, num_coords)
        cls_scores = cls_scores[pts_weights[:,0,0] ==1]
        target = target.view(-1, num_pts, num_coords)[pts_weights == 1].view(-1, num_pts, num_coords)
        gt_labels = gt_labels[pts_weights[:,0,0] ==1]
        num_vec = pred.shape[0]

        pred_interp = F.interpolate(pred.permute(0, 2, 1), self.num_interp, mode='linear',
                                       align_corners=True).permute(0, 2, 1)
        target_interp = F.interpolate(target.permute(0, 2, 1), self.num_interp, mode='linear',
                                       align_corners=True).permute(0, 2, 1)

        # cls_scores = cls_scores.sigmoid()
        # scores, indexs = cls_scores.view(-1).topk(pred.shape[0])
        # pred_labels = indexs % num_classes

        pred = pred.view(num_vec, num_pts, num_coords)
        # pred_labels = pred_labels.view(-1, num_vec)
        target = target.view(num_vec, num_pts, num_coords)
        # gt_labels = gt_labels.view(-1, num_vec)
        # num_batch = pred.shape[0]
        pred_interp = pred_interp.contiguous().view(num_vec, self.num_interp, num_coords)
        target_interp = target_interp.contiguous().view(num_vec, self.num_interp, num_coords)

        pred_grid_idx_x = ((pred_interp[..., 0] - (- real_w/2)) // grid_w).clone().type(torch.int)
        pred_grid_idx_x = torch.clamp(pred_grid_idx_x, min=0, max=real_w // grid_w - 1)
        target_grid_idx_x = ((target_interp[..., 0] - (- real_w/2)) // grid_w).clone().type(torch.int)
        target_grid_idx_x = torch.clamp(target_grid_idx_x, min=0, max=real_w // grid_w - 1)
        pred_grid_idx_y = ((pred_interp[..., 1] - (- real_h/2)) // grid_h).clone().type(torch.int)
        pred_grid_idx_y = torch.clamp(pred_grid_idx_y, min=0, max=real_h // grid_h - 1)
        target_grid_idx_y = ((target_interp[..., 1] - (- real_h / 2)) // grid_h).clone().type(torch.int)
        target_grid_idx_y = torch.clamp(target_grid_idx_y, min=0, max=real_h // grid_h - 1)
        target_grid_idx = torch.cat((target_grid_idx_x.unsqueeze(-1), target_grid_idx_y.unsqueeze(-1)), 2)
        pred_grid_idx = torch.cat((pred_grid_idx_x.unsqueeze(-1), pred_grid_idx_y.unsqueeze(-1)), 2)

        target_mask = torch.zeros(num_vec, int(real_w//grid_w), int(real_h//grid_h), device=target.device)
        pred_mask = torch.zeros_like(target_mask)
        # for batch_idx in range(num_batch):
        for vec_idx in range(num_vec):
            target_idx = target_grid_idx[vec_idx,...].view(-1,num_coords).long()
            target_mask[vec_idx, target_idx[:, 0], target_idx[:, 1]] = 1
            pred_idx = pred_grid_idx[vec_idx,...].view(-1,num_coords).long()
            pred_mask[vec_idx, pred_idx[:, 0], pred_idx[:, 1]] = 1

        loss = F.binary_cross_entropy(pred_mask, target_mask)
        loss *= self.loss_weight

        overlap = (target_mask>0) & (pred_mask>0)
        overlap = torch.sum(overlap.view(num_vec, -1), dim=-1)
        union = (target_mask > 0) | (pred_mask > 0)
        union = torch.sum(union.view(num_vec, -1), dim=-1)
        iou = (overlap / union).view(-1)

        assert iou.shape[0] == torch.sum(pts_weights[:,0,0] == 1)
        iou_full = torch.zeros(pts_weights.shape[0], device=pred.device)
        iou_full[pts_weights[:, 0, 0] == 1] = iou

        return loss, 1-iou_full

@LOSSES.register_module()
class BEVInsLoss1(nn.Module):
    def __init__(self, reduction='mean', num_classes = 3, loss_weight=1.0, num_interp=100):
        super(BEVInsLoss1, self).__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.num_interp = num_interp
        self.num_classes = num_classes

    def forward(self, pred, cls_scores, target, gt_labels, pts_weights, num_vec, real_w, real_h):
        # project to BEV
        if pred.shape[-1] > 2:
            pred=pred[:,:,:2]
        if target.shape[-1] > 2:
            target=target[:,:,:2]
        grid_h = 0.5
        grid_w = 0.5


        cls_scores = cls_scores[pts_weights[:,0,0] ==1]
        cls_scores = cls_scores.sigmoid()

        assigned_idx = pts_weights.mean(-1)
        assigned_idx = torch.any(assigned_idx, -1)

        num_vec, num_pts, num_coords = pred.shape
        pred = pred.view(-1, num_pts, num_coords)[assigned_idx].view(-1, num_pts, num_coords)
        target = target.view(-1, num_pts, num_coords)[assigned_idx].view(-1, num_pts, num_coords)
        gt_labels = gt_labels[assigned_idx]
        num_vec = pred.shape[0]

        pred_interp = F.interpolate(pred.permute(0, 2, 1), self.num_interp, mode='linear',
                                       align_corners=True).permute(0, 2, 1)
        target_interp = F.interpolate(target.permute(0, 2, 1), self.num_interp, mode='linear',
                                       align_corners=True).permute(0, 2, 1)

        # cls_scores = cls_scores.sigmoid()
        # scores, indexs = cls_scores.view(-1).topk(pred.shape[0])
        # pred_labels = indexs % num_classes

        pred = pred.view(num_vec, num_pts, num_coords)
        # pred_labels = pred_labels.view(-1, num_vec)
        target = target.view(num_vec, num_pts, num_coords)
        # gt_labels = gt_labels.view(-1, num_vec)
        # num_batch = pred.shape[0]
        pred_interp = pred_interp.contiguous().view(num_vec, self.num_interp, num_coords)
        target_interp = target_interp.contiguous().view(num_vec, self.num_interp, num_coords)

        pred_grid_idx_x = ((pred_interp[..., 0] - (- real_w/2)) // grid_w).clone().type(torch.int)
        pred_grid_idx_x = torch.clamp(pred_grid_idx_x, min=0, max=real_w // grid_w - 1)
        target_grid_idx_x = ((target_interp[..., 0] - (- real_w/2)) // grid_w).clone().type(torch.int)
        target_grid_idx_x = torch.clamp(target_grid_idx_x, min=0, max=real_w // grid_w - 1)
        pred_grid_idx_y = ((pred_interp[..., 1] - (- real_h/2)) // grid_h).clone().type(torch.int)
        pred_grid_idx_y = torch.clamp(pred_grid_idx_y, min=0, max=real_h // grid_h - 1)
        target_grid_idx_y = ((target_interp[..., 1] - (- real_h / 2)) // grid_h).clone().type(torch.int)
        target_grid_idx_y = torch.clamp(target_grid_idx_y, min=0, max=real_h // grid_h - 1)
        target_grid_idx = torch.cat((target_grid_idx_x.unsqueeze(-1), target_grid_idx_y.unsqueeze(-1)), 2)
        pred_grid_idx = torch.cat((pred_grid_idx_x.unsqueeze(-1), pred_grid_idx_y.unsqueeze(-1)), 2)

        target_mask = torch.zeros(num_vec, int(real_w//grid_w), int(real_h//grid_h), self.num_classes, device=target.device)
        pred_mask = torch.zeros_like(target_mask)
        # for batch_idx in range(num_batch):
        for vec_idx in range(num_vec):
            target_idx = target_grid_idx[vec_idx,...].view(-1,num_coords).long()
            target_mask[vec_idx, target_idx[:, 0], target_idx[:, 1], :] = F.one_hot(gt_labels[vec_idx],
                                                                                    self.num_classes).float()
            pred_idx = pred_grid_idx[vec_idx,...].view(-1,num_coords).long()
            pred_mask[vec_idx, pred_idx[:, 0], pred_idx[:, 1], :] = cls_scores[vec_idx]

        loss = F.binary_cross_entropy(pred_mask, target_mask)
        loss *= self.loss_weight

        # import matplotlib.pyplot as plt
        # plt.imshow(target_mask[0, :, :].cpu().numpy())
        # plt.show()

        # overlap = (target_mask>0) & (pred_mask>0)
        # overlap = torch.sum(overlap.view(num_vec, -1), dim=-1)
        # union = (target_mask > 0) | (pred_mask > 0)
        # union = torch.sum(union.view(num_vec, -1), dim=-1)
        # iou = (overlap / union).view(-1)

        # assert iou.shape[0] == torch.sum(pts_weights[:,0,0] == 1)
        # iou_full = torch.zeros(pts_weights.shape[0], device=pred.device)
        # iou_full[pts_weights[:, 0, 0] == 1] = iou

        return loss# , 1-iou
