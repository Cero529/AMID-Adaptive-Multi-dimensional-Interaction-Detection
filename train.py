import argparse

import toml
import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping

from dataset.fakeavceleb import FakeavcelebDataModule
# from dataset.dfdc import DFDCDataModule
from model import AVDF, AVDF_Ensemble, AVDF_Multilabel, AVDF_Multiclass, MRDF_Margin, MRDF_CE, MRDF_Interpretable
from src.utils import LrLogger, EarlyStoppingLR

import os, time, random
import numpy as np
import logging

# log recorder
def set_log(args):

    logs_dir = os.path.join(args.outputs, 'log')
    if not os.path.exists(logs_dir):
        os.makedirs(logs_dir)
    log_name_time = time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time()))
    log_file_path = os.path.join(logs_dir, f'{args.save_name}-{log_name_time}.log')

    # set logging
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    for ph in logger.handlers:
        logger.removeHandler(ph)
    # add FileHandler to log file
    formatter_file = logging.Formatter('%(asctime)s:%(levelname)s:%(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_file_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter_file)
    logger.addHandler(fh)
    # add StreamHandler to terminal outputs
    formatter_stream = logging.Formatter('%(message)s')
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(formatter_stream)
    logger.addHandler(ch)
    return logger


parser = argparse.ArgumentParser(description="MRDF training")
parser.add_argument("--dataset", type=str, default='fakeavceleb')
parser.add_argument("--model_type", type=str, default='MRDF_Interpretable')
parser.add_argument("--data_root", type=str, default=r'E:\deepfake_data\FakeAVCaleb\FakeAVCeleb_v1.2')
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--num_workers", type=int, default=16)
parser.add_argument("--gpus", type=int, default=1)
parser.add_argument("--precision", default=16)
parser.add_argument("--num_train", type=int, default=None)
parser.add_argument("--num_val", type=int, default=None)
parser.add_argument("--max_epochs", type=int, default=50)
parser.add_argument("--min_epochs", type=int, default=10)  # OPTIMIZED: 从15降低到10，避免过度训练
parser.add_argument("--patience", type=int, default=8)  # OPTIMIZED: 从5增加到8，给模型足够探索时间
parser.add_argument("--log_steps", type=int, default=20)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--save_name", type=str, default='MRDF_Interpretable_full')
parser.add_argument("--learning_rate", type=float, default=5e-4)  # OPTIMIZED: 从1e-3降低到5e-4
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--margin_audio", type=float, default=0.0)
parser.add_argument("--margin_visual", type=float, default=0.0)
parser.add_argument("--margin_contrast", type=float, default=0.0)
parser.add_argument("--pretrained_hubert", type=str, default=r'E:\deepfake_xcl\MRDF-main\pretrained\base_lrs3_iter5.pt', help="Path to pretrained AV-HuBERT checkpoint")
parser.add_argument("--outputs", type=str, default=r'E:\deepfake_xcl\MRDF-main2\output2')

def dict_to_str(src_dict):
    dst_str = ""
    for key in src_dict.keys():
        dst_str += " %s: %.4f " %(key, src_dict[key])
    return dst_str

def set_seed(seed):
    # seed init.
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # torch seed init.
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True  # 修改: 启用cuDNN以保证正常训练速度

    # https://pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'

    # avoiding nondeterministic algorithms (see https://pytorch.org/docs/stable/notes/randomness.html)
    # 注意: 某些操作可能不支持deterministic模式，如遇错误可改为False
    try:
        # warn_only=True 允许不支持的操作继续运行，只发出警告
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as e:
        print(f"Warning: Could not enable deterministic algorithms: {e}")
        print("Training will continue without full determinism.")


if __name__ == '__main__':
    args = parser.parse_args()
    
    # Fix for Windows multiprocessing issues
    import platform
    if platform.system() == 'Windows' and args.num_workers > 0:
        print(f"Warning: Windows detected. Setting num_workers from {args.num_workers} to 0 to avoid multiprocessing issues.")
        args.num_workers = 0
    
    # 设置matmul精度以充分利用Tensor Cores
    torch.set_float32_matmul_precision('high')
    
    set_seed(42)
    
    logger = set_log(args)

    learning_rate = args.learning_rate 
    weight_decay = args.weight_decay
    dataset = args.dataset

    print("pytorch version: ", torch.__version__)
    print("cuda version: ", torch.version.cuda)
    print("cudnn version: ", torch.backends.cudnn.version())
    print("gpu name: ", torch.cuda.get_device_name())
    print("gpu index: ", torch.cuda.current_device())

    results = []

    model_dict = {'AVDF': AVDF, 'AVDF_Ensemble': AVDF_Ensemble, 'AVDF_Multilabel': AVDF_Multilabel, 'AVDF_Multiclass': AVDF_Multiclass, 'MRDF_Margin': MRDF_Margin, 'MRDF_CE': MRDF_CE, 'MRDF_Interpretable': MRDF_Interpretable} 
    for train_fold in ['train_1.txt', 'train_2.txt', 'train_3.txt', 'train_4.txt', 'train_5.txt']:
    # for train_fold in ['train_5.txt', 'train_1.txt']:
        args.save_name_id = args.save_name + '_' + train_fold[:-4]

        # Create model with appropriate parameters
        if args.model_type == 'MRDF_Interpretable':
            model = model_dict[args.model_type](
                margin_contrast=args.margin_contrast,
                margin_audio=args.margin_audio,
                margin_visual=args.margin_visual,
                weight_decay=weight_decay,
                learning_rate=learning_rate,
                distributed=args.gpus > 1,
                # Interpretable model specific parameters (OPTIMIZED - 方案A)
                use_lora=True,
                lora_rank=16,  # 保持16
                lora_alpha=24.0,  # OPTIMIZED: 从16.0增加到24.0 (scaling=1.5)
                lora_num_heads=3,
                lora_dropout=0.1,
                use_disentangle=True,
                disentangle_dim=256,
                disentangle_layers=3,  # OPTIMIZED: 从2增加到3
                ortho_weight=0.03,  # 保持0.03
                recon_weight=0.15,  # OPTIMIZED: 从0.1增加到0.15
                lambda_ce=1.0,
                lambda_contrast=1.0,
                lambda_margin=1.0,
                lambda_disentangle=0.5,
                lambda_lora_reg=0.03  # OPTIMIZED: 从0.01增加到0.03
            )
        else:
            model = model_dict[args.model_type](
                margin_contrast=args.margin_contrast,
                margin_audio=args.margin_audio,
                margin_visual=args.margin_visual,
                weight_decay=weight_decay,
                learning_rate=learning_rate,
                distributed=args.gpus > 1
            )

        # Load pretrained AV-HuBERT weights if provided
        if args.pretrained_hubert and os.path.exists(args.pretrained_hubert):
            logger.info(f"Loading pretrained AV-HuBERT weights from {args.pretrained_hubert}")
            checkpoint = torch.load(args.pretrained_hubert, map_location='cpu', weights_only=False)
            # Handle different checkpoint formats
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'args' in checkpoint:
                state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # Load weights into the AV-HuBERT model
            model_dict_to_load = {}
            for k, v in state_dict.items():
                # Map checkpoint keys to model keys
                if k.startswith('feature_extractor_audio') or k.startswith('feature_extractor_video'):
                    model_dict_to_load['model.' + k] = v
                elif k.startswith('encoder') or k.startswith('layer_norm') or k.startswith('post_extract_proj'):
                    model_dict_to_load['model.' + k] = v
                elif k.startswith('final_proj'):
                    model_dict_to_load['model.' + k] = v
                else:
                    # Try direct mapping
                    model_dict_to_load['model.' + k] = v
            
            # Load with strict=False to allow partial loading
            missing_keys, unexpected_keys = model.model.load_state_dict(model_dict_to_load, strict=False)
            if missing_keys:
                logger.info(f"Missing keys (will use random init): {len(missing_keys)} keys")
            if unexpected_keys:
                logger.info(f"Unexpected keys (ignored): {len(unexpected_keys)} keys")
            logger.info("Pretrained weights loaded successfully")
        elif args.pretrained_hubert:
            logger.warning(f"Pretrained checkpoint not found: {args.pretrained_hubert}, training from scratch")

        # Use data_root if provided, otherwise use dataset (for backward compatibility)
        data_root = args.data_root if args.data_root else args.dataset
        
        dm = FakeavcelebDataModule(
            root=data_root,
            train_fold = train_fold,
            batch_size=args.batch_size, num_workers=args.num_workers,
            take_train=args.num_train, take_dev=args.num_val,
        )

        try:
            precision = int(args.precision)
        except ValueError:
            precision = args.precision

        # Use val_loss as monitoring metric (available in all models)
        monitor = "val_loss"
        early_stop_callback = EarlyStopping(
            monitor=monitor, 
            min_delta=0.001,  # OPTIMIZED: 添加最小改善阈值，要求至少0.1%的改善
            patience=args.patience, 
            verbose=True,  # OPTIMIZED: 改为True，方便监控早停行为
            mode="min"
        )

        # Set strategy based on number of GPUs
        strategy = "ddp" if args.gpus > 1 else "auto"
        
        # Create checkpoint callback
        checkpoint_callback = ModelCheckpoint(
            dirpath=f"{args.outputs}/ckpts/{args.model_type}", 
            save_last=True,  # 保存最后一个epoch的模型作为备份
            save_top_k=3,    # 保存验证loss最好的3个模型
            filename=args.model_type + '_' + args.save_name_id + '_' + "{epoch}-{val_loss:.3f}",
            monitor=monitor, 
            mode="min",      # 保存最小loss的模型
            auto_insert_metric_name=False  # 避免重复添加metric名称
        )
        
        trainer = Trainer(log_every_n_steps=args.log_steps, precision=precision, min_epochs=args.min_epochs, max_epochs=args.max_epochs,
            callbacks=[
                checkpoint_callback,
                LrLogger(),
                EarlyStoppingLR(lr_threshold=1e-7),
                early_stop_callback

            ], enable_checkpointing=True,
            benchmark=False,  # 与set_seed保持一致，保证可复现性
            num_sanity_val_steps=0,
            deterministic='warn',  # 使用warn模式：尽量确定性，遇到不支持的操作时警告而非报错
            accelerator="auto",
            devices=args.gpus,
            strategy=strategy,
            gradient_clip_val=1.0,  # OPTIMIZED: 添加梯度裁剪防止梯度爆炸
        )

        # print(args.learning_rate, args.weight_decay, args.margin_audio, args.margin_visual, args.margin_contrast)
        trainer.fit(model, dm, ckpt_path=args.resume if args.resume else None)

        # test - 使用最佳checkpoint
        model.eval()
        # 获取最佳模型路径
        best_model_path = checkpoint_callback.best_model_path
        logger.info(f'Loading best checkpoint: {best_model_path}')
        
        # 使用最佳checkpoint进行测试
        if best_model_path:
            result = trainer.test(model, dm.test_dataloader(), ckpt_path=best_model_path)
        else:
            logger.warning('No best checkpoint found, using current model weights')
            result = trainer.test(model, dm.test_dataloader())
        
        results.append(result)
        print(result)
        logger.info('Result of ' + train_fold + ': ' + dict_to_str(result[0]))

    def dict_mean(dict_list):
        mean_dict = {}
        for key in dict_list[0][0].keys():
            mean_dict[key] = sum(d[0][key] for d in dict_list) / len(dict_list)
        return mean_dict


    print(results)
    print(dict_mean(results))
    logger.info('Final Average Performance: ' + dict_to_str(dict_mean(results)))



