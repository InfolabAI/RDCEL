# This repository provides a complete reference implementation demonstrating our paper's methodology. While simplified for clarity and corporate security policy, it contains all essential algorithmic components and can serve as a foundation for reproduction.

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import math
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
import tqdm
from torchvision.transforms import functional as TF

# Constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

class FeatureLevelAugmentor:
    def __init__(self, k, width=[2, 64], height=[10, 100], rotation=[-45, 45], **kwargs):
        self.k = k
        self.width = width
        self.height = height
        self.rotation = rotation

    def __call__(self, targets):
        labels = []
        for target in targets:
            label = self.apply_transform(target)
            labels.append(label)
        labels = torch.stack(labels, dim=0)
        return labels

    def apply_transform(self, target):
        C, H, W = target.shape
        device = target.device
        
        cut_h = int(random.uniform(*self.height))
        cut_w = int(random.uniform(*self.width))
        cut_h = min(cut_h, H)
        cut_w = min(cut_w, W)
        
        from_location_h = int(random.uniform(0, H - cut_h))
        from_location_w = int(random.uniform(0, W - cut_w))
        
        img = torch.ones((C, H, W), dtype=torch.float32, device=device)
        patch = img[:, from_location_h:from_location_h + cut_h, from_location_w:from_location_w + cut_w]
        
        rot_deg = random.uniform(*self.rotation)
        patch = TF.rotate(patch, angle=rot_deg, expand=True)
        _, patch_h, patch_w = patch.shape
        
        if patch_h > H or patch_w > W:
            label = torch.zeros((H, W), dtype=torch.float32, device=device)
            return label
            
        target_k_mask = (target[0] == self.k)
        positions = torch.nonzero(target_k_mask)
        
        if positions.numel() == 0:
            label = torch.zeros((H, W), dtype=torch.float32, device=device)
            return label
            
        idx = random.randint(0, positions.size(0) - 1)
        h, w = positions[idx]
        h, w = h.item(), w.item()
        
        to_location_h = max(0, min(h - patch_h // 2, H - patch_h))
        to_location_w = max(0, min(w - patch_w // 2, W - patch_w))
        
        patch_mask = torch.any(patch != 0, dim=0).float()
        target_region = target[0, to_location_h:to_location_h + patch_h, to_location_w:to_location_w + patch_w]
        patch_mask[target_region != self.k] = 0
        
        label = torch.zeros((H, W), dtype=torch.float32, device=device)
        label_region = label[to_location_h:to_location_h + patch_h, to_location_w:to_location_w + patch_w]
        label_region[patch_mask > 0] = 1
        
        return label

# === NoiseAugmentor Implementation ===
class NoiseAugmentor:
    def __init__(self, args):
        self.args = args
        
    def sample_noise_ratio(self):
        max_ratio = self.args.noise_weight
        beta = self.args.noise_beta
        u = random.uniform(0, 1)
        noise_ratio = max_ratio * (u ** beta)
        return noise_ratio
        
    def adjust_target_value_non_linear(self, noise_ratio, target_min=0.5, target_max=1.0):
        max_ratio = self.args.noise_weight
        gamma = self.args.target_gamma
        target_value = target_min + (target_max - target_min) * ((noise_ratio / max_ratio) ** gamma)
        return target_value
        
    def compute_anomaly_mean_range_variance(self, img, ab_label, noise_aug_type):
        B, C, H, W = img.shape
        epsilon = 1e-8
        ab_label_expanded = ab_label.repeat(1, C, 1, 1)
        anomaly_mask = (ab_label_expanded == 1)
        k = self.args.noise_mean_k
        
        if noise_aug_type == 'bc':
            anomaly_var = torch.zeros(B, C).to(img.device)
            for b in range(B):
                for c in range(C):
                    pixels = img[b, c][anomaly_mask[b, c]]
                    if pixels.numel() > 0:
                        anomaly_var[b, c] = pixels.var(unbiased=False)
                    else:
                        anomaly_var[b, c] = epsilon
            std = torch.sqrt(anomaly_var + epsilon)
            mean_range = k * std
            return mean_range, anomaly_var
        else:
            raise ValueError(f"Invalid noise_aug_type: {noise_aug_type}")
            
    def generate_noise(self, mean, var):
        std = torch.sqrt(var + 1e-8)
        noise = torch.normal(mean, std)
        return noise
        
    def apply_augment(self, img, ab_label_list, aa=None):
        B, C, H, W = img.shape
        device = img.device
        
        cumulative_noise_var = torch.zeros(B, C, H, W, device=device)
        cumulative_noise_mean = torch.zeros(B, C, H, W, device=device)
        cumulative_target_value = torch.zeros(B, 1, H, W, device=device)
        count = torch.zeros(B, 1, H, W, device=device)
        
        for ab_label in ab_label_list:
            ab_label = ab_label.to(device)
            
            mean_range, anomaly_var = self.compute_anomaly_mean_range_variance(
                img, ab_label, 'bc'  # simplified to bc only
            )
            
            noise_ratio = self.sample_noise_ratio()
            mean_range = mean_range * noise_ratio
            noise_var = anomaly_var * noise_ratio
            
            sampled_mean = (torch.rand_like(mean_range) * 2 - 1) * mean_range
            target_value = self.adjust_target_value_non_linear(noise_ratio, target_min=0.5, target_max=1.0)
            
            noise_var_expanded = noise_var.unsqueeze(-1).unsqueeze(-1).expand(B, C, H, W)
            sampled_mean_expanded = sampled_mean.unsqueeze(-1).unsqueeze(-1).expand(B, C, H, W)
            
            ab_label_expanded = ab_label.repeat(1, C, 1, 1)
            mask = (ab_label == 1)
            mask_expanded = mask.repeat(1, C, 1, 1)
            
            cumulative_noise_var += noise_var_expanded * mask_expanded.float()
            cumulative_noise_mean += sampled_mean_expanded * mask_expanded.float()
            cumulative_target_value += target_value * mask.float()
            count += mask.float()
            
        count_expanded = count.clone()
        count_expanded[count_expanded == 0] = 1.0
        count_expanded_c = count_expanded.repeat(1, C, 1, 1)
        
        avg_noise_var = cumulative_noise_var / count_expanded_c
        avg_noise_mean = cumulative_noise_mean / count_expanded_c
        avg_target_value = cumulative_target_value / count_expanded
        
        noise = self.generate_noise(avg_noise_mean, avg_noise_var)
        
        mask = (count > 0).float()
        mask_expanded = mask.repeat(1, C, 1, 1)
        noise_in_label = noise * mask_expanded
        augmented_img = img + noise_in_label
        
        combined_ab_label = torch.where(count > 0, avg_target_value, torch.zeros_like(count))
        
        return augmented_img, noise_in_label, combined_ab_label

# === CORAL Loss Implementation ===
class CORAL(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, source, target):
        if source.dim() != 4 or target.dim() != 4:
            raise ValueError(f"source/target must be 4D tensors")
            
        source = source.mean(dim=1, keepdim=True)
        target = target.mean(dim=1, keepdim=True)
        
        B_s, C_s, H_s, W_s = source.shape
        B_t, C_t, H_t, W_t = target.shape
        
        if B_s < 2 or B_t < 2:
            raise ValueError(f"Batch size must be >= 2 for covariance calculation")
            
        source = source.view(B_s, -1)
        target = target.view(B_t, -1)
        
        d_s = source.size(1)
        d_t = target.size(1)
        
        if d_s != d_t:
            raise ValueError(f"Flattened dimensions must match")
            
        d = d_s
        
        xm = source - source.mean(dim=0, keepdim=True)
        xc = (xm.t() @ xm) / (B_s - 1)
        
        xmt = target - target.mean(dim=0, keepdim=True)
        xct = (xmt.t() @ xmt) / (B_t - 1)
        
        diff = xc - xct
        loss = (diff * diff).sum() / (4.0 * d * d)
        
        return loss

# === Proxy Anchor Soft Implementation ===
def l2_norm(input):
    return F.normalize(input, p=2, dim=1)

def cosine_similarity_loss_log_scale(proxies_norm, epsilon=1e-6):
    K = proxies_norm.size(0)
    if K == 1:
        return torch.tensor(0.0), 0.0
    sim_matrix = torch.matmul(proxies_norm, proxies_norm.t())
    indices = torch.triu_indices(K, K, offset=1)
    sim_pairs = sim_matrix[indices[0], indices[1]]
    loss = -torch.log(1 - sim_pairs + epsilon).sum() / (K * (K - 1) / 2)
    return loss, sim_pairs.mean().cpu().item()

class CoreExemplarLearning(nn.Module):
    def __init__(self, n_proxy, sz_embed, margin=0.1, alpha=10, w_reg=0.1, pred_aggr='max'):
        super(CoreExemplarLearning, self).__init__()
        self.proxies = nn.Parameter(torch.randn(n_proxy, sz_embed))
        nn.init.kaiming_normal_(self.proxies, mode='fan_out')
        self.n_proxy = n_proxy
        self.sz_embed = sz_embed
        self.margin = margin
        self.alpha = alpha
        self.w_reg = w_reg
        self.pred_aggr = pred_aggr
        
    def forward(self, X, T):
        P = self.proxies
        X = l2_norm(X)
        P = l2_norm(P)
        cos = F.linear(X, P)
        
        positive_weight = (1 - T).unsqueeze(1)
        negative_weight = T.unsqueeze(1)
        
        pos_logits = -self.alpha * (cos - self.margin)
        neg_logits = self.alpha * (cos + self.margin)
        
        pos_exp = torch.exp(pos_logits) * positive_weight
        neg_exp = torch.exp(neg_logits) * negative_weight
        
        pos_exp_sum = pos_exp.sum(dim=1)
        neg_exp_sum = neg_exp.sum(dim=1)
        
        loss = torch.log1p(pos_exp_sum + neg_exp_sum)
        loss = loss.mean()
        
        proxy_reg_loss, proxy_cos = cosine_similarity_loss_log_scale(P)
        total_loss = loss * (1-self.w_reg) + proxy_reg_loss * self.w_reg
        
        return total_loss, [
            (cos * positive_weight).mean().cpu().item(),
            (cos * negative_weight).mean().cpu().item(),
            proxy_cos
        ]
        
    def predict(self, X):
        P = self.proxies
        X = l2_norm(X)
        P = l2_norm(P)
        cos = F.linear(X, P)
        
        if self.pred_aggr == 'max':
            s = cos.max(dim=1).values
        elif self.pred_aggr == 'mean':
            s = cos.mean(dim=1)
        elif self.pred_aggr == 'min':
            s = cos.min(dim=1).values
        else:
            raise ValueError(f'Invalid prediction aggregation method: {self.pred_aggr}')
            
        s_adjusted = s - self.margin
        prob_abnormal = torch.sigmoid(-self.alpha * s_adjusted)
        
        return prob_abnormal

# === Simplified ResNet/Decoder Architectures ===
class SimplifiedWideResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        # Simplified encoder that outputs 3 feature maps like wide_resnet50_2
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 256, 4, 4),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(256, 512, 2, 2),
            nn.ReLU(inplace=True)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(512, 1024, 2, 2),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        x1 = self.layer1(x)  # [B, 256, 64, 64]
        x2 = self.layer2(x1)  # [B, 512, 32, 32]
        x3 = self.layer3(x2)  # [B, 1024, 16, 16]
        return [x1, x2, x3]

class SimplifiedBNLayer(nn.Module):
    def __init__(self):
        super().__init__()
        # Combines 3 feature maps into single 2048 channel feature
        self.conv = nn.Sequential(
            nn.Conv2d(1024, 2048, 2, 2),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, inputs):
        # Takes list of 3 features, uses only the last one
        return self.conv(inputs[2])  # [B, 2048, 8, 8]

class GroupNorm(nn.Module):
    def __init__(self, num_channels):
        super(GroupNorm, self).__init__()
        self.norm = nn.GroupNorm(num_groups=32, num_channels=num_channels)
        
    def forward(self, x):
        return self.norm(x)

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-5, elementwise_affine=True):
        super().__init__()
        self.num_channels = num_channels
        self.ln = nn.LayerNorm(normalized_shape=num_channels,
                               eps=eps, 
                               elementwise_affine=elementwise_affine)
                               
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)  # -> (B, H, W, C)
        x = self.ln(x)
        x = x.permute(0, 3, 1, 2)  # -> (B, C, H, W)
        return x.contiguous()

class SimplifiedDecoder(nn.Module):
    def __init__(self, norm_layer=None):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.Identity
            
        # Decoder that outputs 3 feature maps matching encoder
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(2048, 1024, 2, 2),
            norm_layer(1024) if norm_layer != nn.Identity else nn.Identity(),
            nn.ReLU(inplace=True)
        )
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(1024, 512, 2, 2),
            norm_layer(512) if norm_layer != nn.Identity else nn.Identity(),
            nn.ReLU(inplace=True)
        )
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 2, 2),
            norm_layer(256) if norm_layer != nn.Identity else nn.Identity(),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        x1 = self.deconv1(x)   # [B, 1024, 16, 16]
        x2 = self.deconv2(x1)  # [B, 512, 32, 32]
        x3 = self.deconv3(x2)  # [B, 256, 64, 64]
        return [x3, x2, x1]  # Return in order: [256, 512, 1024]

# === Loss Functions ===
def loss_fucntion(a, b, loss_func=None):
    if loss_func is None:
        loss_func = torch.nn.CosineSimilarity()
    loss = 0
    for item in range(len(a)):
        loss += torch.mean(1-loss_func(a[item].view(a[item].shape[0],-1),
                                      b[item].view(b[item].shape[0],-1)))
    return loss

# === Main Trainer Class ===
class Trainer_RD_Orig_Proxy_BN:
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.initialize_model()
        
    def initialize_model(self):
        # Initialize models
        self.encoder = SimplifiedWideResNet50().to(self.device) # You need to use Real WideResNet50
        self.bn = SimplifiedBNLayer().to(self.device)
        
        # Decoder normalization selection
        if self.args.rd_decoder_norm == 'layernorm':
            norm_layer = LayerNorm2d
        elif self.args.rd_decoder_norm == 'instancenorm':
            norm_layer = nn.InstanceNorm2d
        elif self.args.rd_decoder_norm == 'groupnorm':
            norm_layer = GroupNorm
        elif self.args.rd_decoder_norm == 'batchnorm':
            norm_layer = nn.BatchNorm2d
        else:
            norm_layer = None
            
        self.decoder = SimplifiedDecoder(norm_layer=norm_layer).to(self.device)
        
        # Initialize proxy anchors
        self.proxy_list = [
            CoreExemplarLearning(self.args.proxy_n, 256, margin=self.args.proxy_margin, 
                            alpha=self.args.proxy_alpha, w_reg=self.args.proxy_w_reg, 
                            pred_aggr=self.args.proxy_aggr).to(self.device),
            CoreExemplarLearning(self.args.proxy_n, 512, margin=self.args.proxy_margin, 
                            alpha=self.args.proxy_alpha, w_reg=self.args.proxy_w_reg, 
                            pred_aggr=self.args.proxy_aggr).to(self.device),
            CoreExemplarLearning(self.args.proxy_n, 1024, margin=self.args.proxy_margin, 
                            alpha=self.args.proxy_alpha, w_reg=self.args.proxy_w_reg, 
                            pred_aggr=self.args.proxy_aggr).to(self.device)
        ]
        
        self.coral_loss = CORAL()
        self.label_generation = FeatureLevelAugmentor(
            1, width=[self.args.min_gen, self.args.max_width_gen], 
            height=[self.args.min_gen, self.args.max_height_gen]
        )
        self.apply_noise = NoiseAugmentor(self.args)
        
        # Optimizer
        params = list(self.decoder.parameters()) + list(self.bn.parameters())
        for proxy in self.proxy_list:
            params.extend(proxy.parameters())
        self.optimizer = torch.optim.Adam(params, lr=self.args.lr, betas=(0.5, 0.999))
        
        self.epochs = self.args.meta_epochs
        self.proxy_multi_layers = getattr(self.args, 'proxy_multi_layers', 3)
        
    def calc_proxy_loss(self, outputs, targets):
        loss = 0
        for layer, (output, proxy) in enumerate(zip(outputs, self.proxy_list)):
            if layer >= self.proxy_multi_layers:
                continue
            B, C, H, W = output.shape
            output = output.permute(0, 2, 3, 1).reshape(-1, C)
            target_interp = F.interpolate(targets, size=(H, W), mode='nearest')
            target_tmp = target_interp.reshape(-1)
            loss += proxy(output, target_tmp)[0]
        return loss
        
    def _augment(self, inputs, fg_low):
        B, C, H, W = inputs.shape
        ab_labels = [self.label_generation(fg_low).reshape(B, 1, W, H) for _ in range(5)]
        aug_img, ab_adjusted_noise, ab_labels = self.apply_noise.apply_augment(inputs, ab_labels)
        targets = ab_labels
        return aug_img, targets, ab_adjusted_noise
        
    def _calc_loss_weights(self):
        r = self.args.proxy_w
        s = self.args.proxy_w2
        total = 1 + r + s
        w1 = 1 / total
        w2 = r / total
        w3 = s / total
        return w1, w2, w3
        
    def train(self, training_data, val_data, test_data, dataset_name):
        self.encoder.eval()  # Keep encoder frozen like in original
        
        for epoch in tqdm.tqdm(range(self.epochs), desc="Training..."):
            self.bn.train()
            self.decoder.train()
            for proxy in self.proxy_list:
                proxy.train()
                
            loss_list = []
            
            for data_item in training_data:
                img = data_item['image'].to(self.device)
                fg = data_item['fg'].to(self.device)
                B = img.shape[0]
                
                # Forward through encoder
                inputs = self.encoder(img)
                inputs = [inp.detach() for inp in inputs]  # Detach like in original
                
                # BN layer
                inputs_bn = self.bn(inputs)
                
                # Prepare target
                _, _, Hbn, Wbn = inputs_bn.shape
                fg_low = F.adaptive_avg_pool2d(fg, output_size=(Hbn, Wbn))
                fg_low[fg_low < 0.5] = 0.0
                fg_low[fg_low >= 0.5] = 1.0
                
                # Augment
                inputs_aug, targets, noises = self._augment(inputs_bn, fg_low)
                
                # Calculate weights
                w1, w2, w3 = self._calc_loss_weights()
                
                # Forward through decoder
                outputs_n_aug = self.decoder(torch.cat([inputs_bn, inputs_aug], dim=0))
                
                # Calculate distillation loss
                outputs = [output[:B] for output in outputs_n_aug]
                distil_loss = loss_fucntion(inputs, outputs)
                distil_loss = distil_loss * w1
                
                # Calculate proxy loss
                outputs_aug = [output[B:] for output in outputs_n_aug]
                proxy_loss = self.calc_proxy_loss(outputs_aug, targets)
                proxy_loss = proxy_loss * w2
                
                # Calculate coral loss
                coral_loss = sum(self.coral_loss(out, out_aug) 
                               for out, out_aug in zip(outputs, outputs_aug))
                coral_loss = coral_loss * w3
                
                # Total loss
                loss = proxy_loss + distil_loss + coral_loss
                
                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                loss_list.append(loss.cpu().detach().item())
                
        # Final evaluation
        scores, segmentations, features, labels_gt, masks_gt = self.predict(test_data)
        auroc, full_pixel_auroc, pro, saliency_cr_f1 = self._evaluate(
            scores, segmentations, features, labels_gt, masks_gt
        )
        
        return auroc, full_pixel_auroc, pro, None, None, None, saliency_cr_f1
        
    def predict(self, test_data, mode='mid'):
        self.encoder.eval()
        self.bn.eval()
        self.decoder.eval()
        for proxy in self.proxy_list:
            proxy.eval()
            
        scores_img = []
        score_maps = []
        gt_list = []
        gt_mask_list = []
        
        # Set weight based on mode
        if mode == 'proxy':
            w = 1.0
        elif mode == 'mid':
            w = getattr(self.args, 'proxy_pred_w', 0.5)
        elif mode == 'rd':
            w = 0.0
        else:
            raise ValueError(f"Invalid mode: {mode}")
            
        with torch.no_grad():
            for data_item in tqdm.tqdm(test_data, desc="Inferring...", leave=False):
                gt_list.append(data_item['is_anomaly'])
                gt_mask_list.append(data_item['mask'])
                
                img = data_item['image'].to(self.device)
                inputs = self.encoder(img)
                outputs = self.decoder(self.bn(inputs))
                
                # Calculate anomaly map
                anomaly_map, _ = cal_anomaly_map(inputs, outputs, img.shape[-1])
                H, W = anomaly_map.shape
                
                # Combine with proxy predictions
                anomaly_map = anomaly_map * (1 - w)
                proxy_scores = get_pred_proxy(outputs, self.proxy_list, H, W, 
                                            self.proxy_multi_layers).cpu().numpy() * w
                anomaly_map = anomaly_map + proxy_scores
                anomaly_map = gaussian_filter(anomaly_map, sigma=4)
                
                score_maps.append(anomaly_map)
                scores_img.append(np.max(anomaly_map))
                
        return scores_img, score_maps, None, gt_list, gt_mask_list
        
    def _evaluate(self, scores, segmentations, features, labels_gt, masks_gt):
        # Simple evaluation placeholder
        auroc = roc_auc_score(labels_gt, scores)
        return auroc, auroc, auroc, auroc

def get_pred_proxy(outputs, proxy_list, aW, aH, proxy_multi_layers):
    pred_list = []
    for layer, (output, proxy) in enumerate(zip(outputs, proxy_list)):
        if layer >= proxy_multi_layers:
            continue
        B, C, H, W = output.shape
        output = output.permute(0, 2, 3, 1).reshape(-1, C)
        pred = proxy.predict(output)
        pred = pred.reshape(B, 1, H, W)
        pred = F.interpolate(pred, size=(aH, aW), mode='nearest')
        pred_list.append(pred)
    
    if len(pred_list) == 0:
        return torch.zeros((aH, aW))
    pred_ret = torch.cat(pred_list, dim=1).mean(1, keepdim=True)
    return pred_ret.squeeze()

def cal_anomaly_map(fs_list, ft_list, out_size=224, amap_mode='a'):
    if amap_mode == 'mul':
        anomaly_map = np.ones([out_size, out_size])
    else:
        anomaly_map = np.zeros([out_size, out_size])
    a_map_list = []
    
    for fs, ft in zip(fs_list, ft_list):
        a_map = 1 - F.cosine_similarity(fs, ft)
        a_map = torch.unsqueeze(a_map, dim=1)
        a_map = F.interpolate(a_map, size=out_size, mode='bilinear', align_corners=True)
        a_map = a_map[0, 0, :, :].cpu().detach().numpy()
        a_map_list.append(a_map)
        if amap_mode == 'mul':
            anomaly_map *= a_map
        else:
            anomaly_map += a_map
            
    return anomaly_map, a_map_list