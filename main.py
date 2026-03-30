from tqdm import tqdm
import network
import utils
import os
import random
import argparse
import logging
from datetime import datetime
import numpy as np

from torch.utils import data
from datasets import VOCSegmentation, Cityscapes
from datasets.custom import CustomSegmentation
from utils import ext_transforms as et
from metrics import StreamSegMetrics

import torch
import torch.nn as nn
try:
    from utils.visualizer import Visualizer
except ImportError:
    Visualizer = None

from PIL import Image
import matplotlib
import matplotlib.pyplot as plt


def get_argparser():
    parser = argparse.ArgumentParser()

    # Datset Options
    parser.add_argument("--data_root", type=str, default='./datasets/data',
                        help="path to Dataset")
    parser.add_argument("--dataset", type=str, default='voc',
                        choices=['voc', 'cityscapes', 'custom'], help='Name of dataset')
    parser.add_argument("--num_classes", type=int, default=None,
                        help="num classes (default: None)")

    # Model Options
    available_models = sorted(name for name in network.modeling.__dict__ if name.islower() and \
                              not (name.startswith("__") or name.startswith('_')) and callable(
                              network.modeling.__dict__[name])
                              )
    parser.add_argument("--model", type=str, default='bsenet_resnet101',
                        choices=available_models, help='model name')
    parser.add_argument("--separable_conv", action='store_true', default=False,
                        help="apply separable conv to decoder and aspp")
    parser.add_argument("--output_stride", type=int, default=16, choices=[8, 16])

    # Train Options
    parser.add_argument("--test_only", action='store_true', default=False)
    parser.add_argument("--save_val_results", action='store_true', default=False,
                        help="save segmentation results to \"./results\"")
    parser.add_argument("--total_epochs", type=int, default=100,
                        help="total training epochs (default: 100)")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="learning rate (default: 0.01)")
    parser.add_argument("--lr_policy", type=str, default='poly', choices=['poly', 'step'],
                        help="learning rate scheduler policy")
    parser.add_argument("--step_size", type=int, default=30,
                        help="step LR decay every N epochs (default: 30)")
    parser.add_argument("--crop_val", action='store_true', default=False,
                        help='crop validation (default: False)')
    parser.add_argument("--batch_size", type=int, default=16,
                        help='batch size (default: 16)')
    parser.add_argument("--val_batch_size", type=int, default=4,
                        help='batch size for validation (default: 4)')
    parser.add_argument("--crop_size", type=int, default=513)
    parser.add_argument("--num_workers", type=int, default=2,
                        help="number of dataloader workers (default: 2)")

    parser.add_argument("--ckpt", default=None, type=str,
                        help="restore from checkpoint")
    parser.add_argument("--continue_training", action='store_true', default=False)
    parser.add_argument("--exp_name", type=str, default=None,
                        help="optional experiment name appended to logs/checkpoints/results")
    parser.add_argument("--log_dir", type=str, default='logs',
                        help="directory for log files")
    parser.add_argument("--checkpoint_dir", type=str, default='checkpoints',
                        help="directory for checkpoint files")
    parser.add_argument("--results_root", type=str, default='results',
                        help="root directory for saved validation visualizations")

    parser.add_argument("--loss_type", type=str, default='cross_entropy',
                        choices=['cross_entropy', 'focal_loss', 'bse', 'bse_v2',
                                 'boundary_weighted_ce'], help="loss type")
    parser.add_argument("--use_class_weights", action='store_true', default=False,
                        help="Use median frequency class balancing weights")
    parser.add_argument("--bse_lambda_b", type=float, default=0.5,
                        help="BSELoss: weight for boundary loss (default: 0.5)")
    parser.add_argument("--bse_boundary_weight", type=float, default=3.0,
                        help="BSELoss: per-pixel weight on boundary regions (default: 3.0)")

    # UGBR options (only used with loss_type=bse_v2)
    parser.add_argument("--bse_lambda_r", type=float, default=1.0,
                        help="BSELossV2: weight for refinement loss (default: 1.0)")
    parser.add_argument("--bse_lambda_g", type=float, default=0.1,
                        help="BSELossV2: weight for gate sparsity regularization (default: 0.1)")
    parser.add_argument("--refine_uncertainty_threshold", type=float, default=0.3,
                        help="BSELossV2: margin threshold for uncertainty region (default: 0.3)")
    parser.add_argument("--gpu_id", type=str, default='0',
                        help="GPU ID")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help='weight decay (default: 1e-4)')
    parser.add_argument("--random_seed", type=int, default=1,
                        help="random seed (default: 1)")
    parser.add_argument("--print_interval", type=int, default=10,
                        help="print interval of loss (default: 10)")
    parser.add_argument("--val_interval", type=int, default=1,
                        help="validate every N epochs (default: 1)")
    parser.add_argument("--download", action='store_true', default=False,
                        help="download datasets")

    # Custom dataset options
    parser.add_argument("--img_folder", type=str, default='images', help="image subfolder name")
    parser.add_argument("--mask_folder", type=str, default='masks_png', help="mask subfolder name")
    parser.add_argument("--train_list", type=str, default=None, help="train file list (relative to data_root)")
    parser.add_argument("--val_list", type=str, default=None, help="val file list (relative to data_root)")

    # PASCAL VOC Options
    parser.add_argument("--year", type=str, default='2012',
                        choices=['2012_aug', '2012', '2011', '2009', '2008', '2007'], help='year of VOC')

    # Visdom options
    parser.add_argument("--enable_vis", action='store_true', default=False,
                        help="use visdom for visualization")
    parser.add_argument("--vis_port", type=str, default='13570',
                        help='port for visdom')
    parser.add_argument("--vis_env", type=str, default='main',
                        help='env for visdom')
    parser.add_argument("--vis_num_samples", type=int, default=8,
                        help='number of samples for visualization (default: 8)')
    return parser


def build_run_name(opts):
    parts = [opts.model, opts.dataset, 'os%d' % opts.output_stride]
    if opts.exp_name:
        parts.append(opts.exp_name)
    return "_".join(parts)


def get_dataset(opts):
    """ Dataset And Augmentation
    """
    if opts.dataset == 'voc':
        train_transform = et.ExtCompose([
            # et.ExtResize(size=opts.crop_size),
            et.ExtRandomScale((0.5, 2.0)),
            et.ExtRandomCrop(size=(opts.crop_size, opts.crop_size), pad_if_needed=True),
            et.ExtRandomHorizontalFlip(),
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
        ])
        if opts.crop_val:
            val_transform = et.ExtCompose([
                et.ExtResize(opts.crop_size),
                et.ExtCenterCrop(opts.crop_size),
                et.ExtToTensor(),
                et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]),
            ])
        else:
            val_transform = et.ExtCompose([
                et.ExtToTensor(),
                et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]),
            ])
        train_dst = VOCSegmentation(root=opts.data_root, year=opts.year,
                                    image_set='train', download=opts.download, transform=train_transform)
        val_dst = VOCSegmentation(root=opts.data_root, year=opts.year,
                                  image_set='val', download=False, transform=val_transform)

    if opts.dataset == 'cityscapes':
        train_transform = et.ExtCompose([
            # et.ExtResize( 512 ),
            et.ExtRandomCrop(size=(opts.crop_size, opts.crop_size)),
            et.ExtColorJitter(brightness=0.5, contrast=0.5, saturation=0.5),
            et.ExtRandomHorizontalFlip(),
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
        ])

        val_transform = et.ExtCompose([
            # et.ExtResize( 512 ),
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
        ])

        train_dst = Cityscapes(root=opts.data_root,
                               split='train', transform=train_transform)
        val_dst = Cityscapes(root=opts.data_root,
                             split='val', transform=val_transform)

    if opts.dataset == 'custom':
        train_transform = et.ExtCompose([
            et.ExtRandomScale((0.5, 2.0)),
            et.ExtRandomCrop(size=(opts.crop_size, opts.crop_size), pad_if_needed=True),
            et.ExtRandomHorizontalFlip(),
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
        ])
        val_transform = et.ExtCompose([
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
        ])
        train_dst = CustomSegmentation(
            root=opts.data_root, split='train', transform=train_transform,
            num_classes=opts.num_classes,
            img_folder=opts.img_folder, mask_folder=opts.mask_folder,
            file_list=opts.train_list)
        val_dst = CustomSegmentation(
            root=opts.data_root, split='val', transform=val_transform,
            num_classes=opts.num_classes,
            img_folder=opts.img_folder, mask_folder=opts.mask_folder,
            file_list=opts.val_list)

    return train_dst, val_dst


def validate(opts, model, loader, device, metrics, ret_samples_ids=None):
    """Do validation and return specified samples"""
    metrics.reset()
    ret_samples = []
    if opts.save_val_results:
        results_dir = os.path.join(opts.results_root, opts.run_name)
        os.makedirs(results_dir, exist_ok=True)
        denorm = utils.Denormalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
        img_id = 0

    with torch.no_grad():
        for i, (images, labels) in tqdm(enumerate(loader)):

            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)

            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            preds = outputs.detach().max(dim=1)[1].cpu().numpy()
            targets = labels.cpu().numpy()

            metrics.update(targets, preds)
            if ret_samples_ids is not None and i in ret_samples_ids:  # get vis samples
                ret_samples.append(
                    (images[0].detach().cpu().numpy(), targets[0], preds[0]))

            if opts.save_val_results:
                for i in range(len(images)):
                    image = images[i].detach().cpu().numpy()
                    target = targets[i]
                    pred = preds[i]

                    image = (denorm(image) * 255).transpose(1, 2, 0).astype(np.uint8)
                    target = loader.dataset.decode_target(target).astype(np.uint8)
                    pred = loader.dataset.decode_target(pred).astype(np.uint8)

                    Image.fromarray(image).save(os.path.join(results_dir, '%d_image.png' % img_id))
                    Image.fromarray(target).save(os.path.join(results_dir, '%d_target.png' % img_id))
                    Image.fromarray(pred).save(os.path.join(results_dir, '%d_pred.png' % img_id))

                    fig = plt.figure()
                    plt.imshow(image)
                    plt.axis('off')
                    plt.imshow(pred, alpha=0.7)
                    ax = plt.gca()
                    ax.xaxis.set_major_locator(matplotlib.ticker.NullLocator())
                    ax.yaxis.set_major_locator(matplotlib.ticker.NullLocator())
                    plt.savefig(os.path.join(results_dir, '%d_overlay.png' % img_id),
                                bbox_inches='tight', pad_inches=0)
                    plt.close()
                    img_id += 1

        score = metrics.get_results()
    return score, ret_samples


def setup_logger(opts):
    """Setup logging to both console and file."""
    log_dir = opts.log_dir
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, '%s_%s.log' % (timestamp, opts.run_name))

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # Clear existing handlers
    logger.handlers.clear()
    # File handler
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(fh)
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S'))
    logger.addHandler(ch)

    logging.info("Log file: %s" % log_file)
    logging.info("Options: %s" % vars(opts))
    return log_file


def main():
    opts = get_argparser().parse_args()
    if opts.dataset.lower() == 'voc':
        opts.num_classes = 21
    elif opts.dataset.lower() == 'cityscapes':
        opts.num_classes = 19
    opts.run_name = build_run_name(opts)

    # Setup logging
    log_file = setup_logger(opts)

    # Setup visualization
    vis = Visualizer(port=opts.vis_port,
                     env=opts.vis_env) if opts.enable_vis else None
    if vis is not None:  # display options
        vis.vis_table("Options", vars(opts))

    # ── Validate model/loss combinations ──
    if 'ugbr' in opts.model and opts.loss_type != 'bse_v2':
        raise ValueError(
            f"Model '{opts.model}' requires --loss_type bse_v2, got '{opts.loss_type}'")
    if opts.loss_type == 'bse_v2' and 'ugbr' not in opts.model:
        raise ValueError(
            f"loss_type 'bse_v2' requires a bsenet_ugbr_* model, got '{opts.model}'")

    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info("Device: %s" % device)

    # Setup random seed
    torch.manual_seed(opts.random_seed)
    np.random.seed(opts.random_seed)
    random.seed(opts.random_seed)

    # Setup dataloader
    if opts.dataset == 'voc' and not opts.crop_val:
        opts.val_batch_size = 1

    train_dst, val_dst = get_dataset(opts)
    train_loader = data.DataLoader(
        train_dst, batch_size=opts.batch_size, shuffle=True, num_workers=opts.num_workers,
        drop_last=True)  # drop_last=True to ignore single-image batches.
    val_loader = data.DataLoader(
        val_dst, batch_size=opts.val_batch_size, shuffle=False, num_workers=opts.num_workers)
    logging.info("Dataset: %s, Train set: %d, Val set: %d" %
                 (opts.dataset, len(train_dst), len(val_dst)))

    # Set up model (all models are 'constructed at network.modeling)
    model = network.modeling.__dict__[opts.model](num_classes=opts.num_classes, output_stride=opts.output_stride)
    if opts.separable_conv and 'plus' in opts.model:
        network.convert_to_separable_conv(model.classifier)
    utils.set_bn_momentum(model.backbone, momentum=0.01)

    # Set up metrics
    metrics = StreamSegMetrics(opts.num_classes)

    # Set up optimizer
    optimizer = torch.optim.SGD(params=[
        {'params': model.backbone.parameters(), 'lr': 0.1 * opts.lr},
        {'params': model.classifier.parameters(), 'lr': opts.lr},
    ], lr=opts.lr, momentum=0.9, weight_decay=opts.weight_decay)
    # optimizer = torch.optim.SGD(params=model.parameters(), lr=opts.lr, momentum=0.9, weight_decay=opts.weight_decay)
    # torch.optim.lr_scheduler.StepLR(optimizer, step_size=opts.lr_decay_step, gamma=opts.lr_decay_factor)
    steps_per_epoch = len(train_loader)
    total_itrs = opts.total_epochs * steps_per_epoch
    if opts.lr_policy == 'poly':
        scheduler = utils.PolyLR(optimizer, total_itrs, power=0.9)
    elif opts.lr_policy == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=opts.step_size * steps_per_epoch, gamma=0.1)

    # Compute class weights if requested (median frequency balancing)
    class_weights_tensor = None
    if opts.use_class_weights:
        import numpy as _np_cw
        from collections import Counter
        print("[INFO] Computing median frequency class weights from training set...")
        pixel_counts = Counter()
        for _, lbl in train_dst:
            lbl_np = lbl.numpy() if isinstance(lbl, torch.Tensor) else _np_cw.array(lbl)
            for c in range(opts.num_classes):
                pixel_counts[c] += int((lbl_np == c).sum())
        total = sum(pixel_counts.values())
        freqs = [pixel_counts[c] / total for c in range(opts.num_classes)]
        median_freq = float(_np_cw.median([f for f in freqs if f > 0]))
        weights = [median_freq / max(f, 1e-10) for f in freqs]
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
        print(f"[INFO] Class weights: {[f'{w:.3f}' for w in weights]}")

    # Set up criterion
    if opts.loss_type == 'focal_loss':
        criterion = utils.FocalLoss(ignore_index=255, size_average=True)
    elif opts.loss_type == 'boundary_weighted_ce':
        from utils.loss import BoundaryWeightedCE
        criterion = BoundaryWeightedCE(
            num_classes=opts.num_classes, ignore_index=255,
            boundary_weight=opts.bse_boundary_weight,
            class_weights=class_weights_tensor)
    elif opts.loss_type == 'bse':
        from utils.loss import BSELoss
        criterion = BSELoss(
            num_classes=opts.num_classes, ignore_index=255,
            lambda_b=opts.bse_lambda_b, boundary_weight=opts.bse_boundary_weight,
            class_weights=class_weights_tensor)
    elif opts.loss_type == 'bse_v2':
        from utils.loss import BSELossV2
        criterion = BSELossV2(
            num_classes=opts.num_classes, ignore_index=255,
            lambda_b=opts.bse_lambda_b, lambda_r=opts.bse_lambda_r,
            lambda_g=opts.bse_lambda_g, boundary_weight=opts.bse_boundary_weight,
            refine_uncertainty_threshold=opts.refine_uncertainty_threshold)
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=255, reduction='mean')

    def save_ckpt(path):
        """ save current model
        """
        torch.save({
            "cur_epochs": cur_epochs,
            "cur_itrs": cur_itrs,
            "model_state": model.module.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_score": best_score,
        }, path)
        logging.info("Model saved as %s" % path)

    utils.mkdir(opts.checkpoint_dir)
    # Restore
    best_score = 0.0
    cur_itrs = 0
    cur_epochs = 0
    if opts.ckpt is not None and os.path.isfile(opts.ckpt):
        # https://github.com/VainF/DeepLabV3Plus-Pytorch/issues/8#issuecomment-605601402, @PytaichukBohdan
        checkpoint = torch.load(opts.ckpt, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint["model_state"])
        model = nn.DataParallel(model)
        model.to(device)
        if opts.continue_training:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            cur_itrs = checkpoint.get("cur_itrs", 0)
            cur_epochs = checkpoint.get("cur_epochs", 0)
            best_score = checkpoint['best_score']
            logging.info("Training state restored from %s (epoch %d)" % (opts.ckpt, cur_epochs))
        logging.info("Model restored from %s" % opts.ckpt)
        del checkpoint  # free memory
    else:
        logging.info("[!] Retrain")
        model = nn.DataParallel(model)
        model.to(device)

    # ==========   Train Loop   ==========#
    vis_sample_id = np.random.randint(0, len(val_loader), opts.vis_num_samples,
                                      np.int32) if opts.enable_vis else None  # sample idxs for visualization
    denorm = utils.Denormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # denormalization for ori images

    if opts.test_only:
        model.eval()
        val_score, ret_samples = validate(
            opts=opts, model=model, loader=val_loader, device=device, metrics=metrics, ret_samples_ids=vis_sample_id)
        logging.info(metrics.to_str(val_score))
        return

    interval_loss = 0
    start_epoch = cur_epochs + 1
    logging.info("Start training from epoch %d to %d (%d steps/epoch, %d total steps)" %
                 (start_epoch, opts.total_epochs, steps_per_epoch, total_itrs))

    for cur_epochs in range(start_epoch, opts.total_epochs + 1):
        # =====  Train  =====
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0
        for (images, labels) in train_loader:
            cur_itrs += 1
            epoch_steps += 1

            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)

            optimizer.zero_grad()
            outputs = model(images)
            loss_stats = None
            if isinstance(outputs, tuple) and len(outputs) == 4:
                # UGBR mode (bsenet_ugbr_* model, bse_v2 loss enforced at startup)
                refined, boundary_logit, gate_prob, coarse = outputs
                loss, loss_stats = criterion(refined, boundary_logit, gate_prob, coarse, labels)
            elif isinstance(outputs, tuple) and len(outputs) == 2:
                seg_output, boundary_logit = outputs
                if opts.loss_type in ('bse', 'bse_v2'):
                    loss, loss_stats = criterion(seg_output, boundary_logit, labels)
                else:
                    loss = criterion(seg_output, labels)
            else:
                loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            np_loss = loss.detach().cpu().numpy()
            interval_loss += np_loss
            epoch_loss += np_loss
            if vis is not None:
                vis.vis_scalar('Loss', cur_itrs, np_loss)

            if cur_itrs % opts.print_interval == 0:
                interval_loss = interval_loss / opts.print_interval
                stats_str = ""
                if loss_stats:
                    parts = [f"{k}={v:.4f}" for k, v in loss_stats.items()]
                    stats_str = " | " + ", ".join(parts)
                logging.info("Epoch %d/%d, Step %d/%d, Loss=%.6f%s" %
                             (cur_epochs, opts.total_epochs, epoch_steps, steps_per_epoch,
                              interval_loss, stats_str))
                interval_loss = 0.0

            scheduler.step()

        # =====  End of Epoch  =====
        avg_epoch_loss = epoch_loss / epoch_steps if epoch_steps > 0 else 0
        logging.info("--- Epoch %d/%d finished, Avg Loss=%.6f ---" %
                     (cur_epochs, opts.total_epochs, avg_epoch_loss))

        # =====  Validate  =====
        if cur_epochs % opts.val_interval == 0 or cur_epochs == opts.total_epochs:
            save_ckpt(os.path.join(opts.checkpoint_dir, 'latest_%s.pth' % opts.run_name))
            logging.info("Validation after Epoch %d ..." % cur_epochs)
            model.eval()
            val_score, ret_samples = validate(
                opts=opts, model=model, loader=val_loader, device=device, metrics=metrics,
                ret_samples_ids=vis_sample_id)
            logging.info(metrics.to_str(val_score))
            if val_score['Mean IoU'] > best_score:
                best_score = val_score['Mean IoU']
                save_ckpt(os.path.join(opts.checkpoint_dir, 'best_%s.pth' % opts.run_name))
                logging.info("*** New best Mean IoU: %.4f ***" % best_score)

            if vis is not None:
                vis.vis_scalar("[Val] Overall Acc", cur_itrs, val_score['Overall Acc'])
                vis.vis_scalar("[Val] Mean IoU", cur_itrs, val_score['Mean IoU'])
                vis.vis_table("[Val] Class IoU", val_score['Class IoU'])

                for k, (img, target, lbl) in enumerate(ret_samples):
                    img = (denorm(img) * 255).astype(np.uint8)
                    target = train_dst.decode_target(target).transpose(2, 0, 1).astype(np.uint8)
                    lbl = train_dst.decode_target(lbl).transpose(2, 0, 1).astype(np.uint8)
                    concat_img = np.concatenate((img, target, lbl), axis=2)  # concat along width
                    vis.vis_image('Sample %d' % k, concat_img)

    logging.info("Training complete. Best Mean IoU: %.4f" % best_score)


if __name__ == '__main__':
    main()
