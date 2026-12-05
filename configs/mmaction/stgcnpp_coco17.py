# ST-GCN++ (joint stream, COCO-17 graph) for the move classifier.
# The bundled mmaction2 1.2.0 NTU-60 2D-keypoint config, changed in two ways:
# - data_bn off: the input skeletons are already normalized (hip-centred, torso units,
#   facing +x), and on MPS (torch 2.1.2) the gradient of that input BatchNorm1d's weight
#   is wrong (checked against CPU: every other parameter's gradient matches).
# - num_classes is set by 05_train_stgcn from the move list (+1 for no_move).
# Input: (batch, clips=1, persons=1, frames, 17 joints, 3 channels: x, y, score).
_base_ = 'mmaction::skeleton/stgcnpp/stgcnpp_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d.py'

model = dict(backbone=dict(data_bn_type='none'), cls_head=dict(num_classes=15))
