"""Train custom U-Net models with controlled splits and foreground-aware optimization."""
import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset, DataLoader
from model import UNet

EXPERIMENTS = [('baseline_lr_1e-4',2,1e-4), ('baseline_lr_1e-3',2,1e-3),
               ('baseline_lr_1e-2',2,1e-2), ('deeper_lr_1e-3',3,1e-3)]
THRESHOLDS = (0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def load_data(root, size, split_path):
    records = json.loads((root/'annotations.json').read_text(encoding='utf-8'))
    by_name = {r['image']: r for r in records}
    if len(by_name) != len(records):
        raise ValueError('Duplicate image paths in annotations.json')
    splits = json.loads(split_path.read_text(encoding='utf-8'))
    keys = ('train','validation','test')
    original = [name for key in keys for name in splits[key]]
    if len(original) != len(set(original)) or not set(original) <= set(by_name):
        raise ValueError('Reference split contains overlaps or missing image paths.')
    added = sorted(set(by_name)-set(original))
    splits['train'] = splits['train'] + added
    datasets, fingerprints = [], {}
    for key in keys:
        images, masks = [], []
        if not splits[key]: raise ValueError(f'Empty {key} split')
        for name in splits[key]:
            r = by_name[name]
            with Image.open(root/name) as f: im = f.convert('RGB')
            with Image.open(root/r['mask']) as f: mask = f.convert('L')
            if im.size != mask.size or not mask.getbbox():
                raise ValueError(f'Invalid image/mask pair: {name}')
            if not np.isin(np.asarray(mask), (0,255)).all():
                raise ValueError(f'Non-binary mask: {name}')
            digest = hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            if digest in fingerprints:
                raise ValueError(f'Duplicate image: {name} and {fingerprints[digest]}')
            fingerprints[digest] = name
            images.append(np.asarray(im.resize((size,size),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)/255)
            masks.append((np.asarray(mask.resize((size,size),Image.Resampling.NEAREST))>127).astype(np.float32)[None])
        datasets.append(TensorDataset(torch.from_numpy(np.stack(images)),torch.from_numpy(np.stack(masks))))
    return datasets, splits


def augment(x, y):
    """Apply the same random affine transform to image and mask; photometric changes only to images."""
    b=x.shape[0]; dev=x.device
    def uniform(low,high): return torch.empty(b,device=dev).uniform_(low,high)
    angle=uniform(-15,15)*math.pi/180
    scale=uniform(.85,1.15); flip=torch.where(uniform(0,1)<.5,-1.,1.)
    c=angle.cos()/scale; s=angle.sin()/scale
    theta=torch.stack((c*flip,-s,uniform(-.10,.10),s*flip,c,uniform(-.10,.10)),1).reshape(b,2,3)
    grid=F.affine_grid(theta,x.shape,align_corners=False)
    x=F.grid_sample(x,grid,mode='bilinear',padding_mode='border',align_corners=False)
    y=F.grid_sample(y,grid,mode='nearest',padding_mode='zeros',align_corners=False)
    gain=uniform(.8,1.2)[:,None,None,None]; bias=uniform(-.10,.10)[:,None,None,None]
    x=((x-.5)*gain+.5+bias).clamp(0,1)
    return x,y


def objective(logits, truth):
    bce=F.binary_cross_entropy_with_logits(logits,truth)
    prob=logits.sigmoid(); dims=(1,2,3)
    dice=(2*(prob*truth).sum(dims)+1)/((prob+truth).sum(dims)+1)
    return .5*bce+.5*(1-dice.mean())


def scores(counts):
    n,tp,fp,fn=counts
    return {'accuracy':float(1-(fp+fn)/n),'iou':float(tp/max(tp+fp+fn,1)),
            'dice':float(2*tp/max(2*tp+fp+fn,1)),
            'precision':float(tp/max(tp+fp,1)), 'recall':float(tp/max(tp+fn,1))}


def counts_for(prob, truth, threshold):
    pred=prob>=threshold
    return np.array([truth.numel(),(pred&truth).sum().item(),(pred&~truth).sum().item(),(~pred&truth).sum().item()],dtype=np.int64)


def run_epoch(model, loader, device, optimizer=None, thresholds=(.5,)):
    model.train(optimizer is not None); totals={t:np.zeros(4,dtype=np.int64) for t in thresholds}
    total_loss=0; count=0
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in loader:
            x=x.to(device); y=y.to(device)
            if optimizer is not None:
                x,y=augment(x,y); optimizer.zero_grad(set_to_none=True)
            logits=model(x); loss=objective(logits,y)
            if optimizer is not None:
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step()
            prob=logits.detach().sigmoid(); truth=y.bool()
            for t in thresholds: totals[t]+=counts_for(prob,truth,t)
            total_loss+=loss.item()*len(x); count+=len(x)
    return {t:{'loss':total_loss/count,**scores(c)} for t,c in totals.items()}


def best_threshold(metrics):
    return max(metrics,key=lambda t:(metrics[t]['iou'],-abs(t-.5)))


def plot_predictions(model, data, names, device, threshold, output, name):
    model.eval(); x,y=data.tensors
    with torch.no_grad():
        prob=torch.cat([model(v.to(device)).sigmoid().cpu() for v in x.split(4)])
    pred=prob>=threshold
    rows=[]
    for i in range(len(x)):
        rows.append({'image':names[i],**scores(counts_for(prob[i],y[i].bool(),threshold))})
    write_csv(output/f'{name}_per_image.csv',rows)
    # Use the same first six held-out images for every model; include an error map.
    n=min(6,len(x)); fig,axes=plt.subplots(n,4,figsize=(10,2.5*n),squeeze=False)
    for i in range(n):
        target=y[i,0].bool().numpy(); guess=pred[i,0].numpy()
        overlay=np.zeros((*target.shape,3),dtype=np.float32)
        overlay[target&guess]=[.2,.8,.3]; overlay[guess&~target]=[1,.25,.25]; overlay[target&~guess]=[.25,.55,1]
        arrs=[x[i].permute(1,2,0),target,guess,overlay]
        titles=['Input image','Ground truth',f'Prediction (IoU {rows[i]["iou"]:.2f})','TP green / FP red / FN blue']
        for j,(arr,title) in enumerate(zip(arrs,titles)):
            axes[i,j].imshow(arr,cmap='gray' if j in (1,2) else None,vmin=0,vmax=1)
            axes[i,j].set_title(title,fontsize=9); axes[i,j].axis('off')
    fig.tight_layout(); fig.savefig(output/f'{name}_predictions.png',dpi=130); plt.close(fig)


def comparison(histories, output):
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for name,h in histories.items():
        for ax,key in zip(axes,('val_loss','val_iou')):
            ax.plot([r['epoch'] for r in h],[r[key] for r in h],label=name)
    for ax,title in zip(axes,('Validation BCE + Dice loss','Validation IoU (threshold 0.5)')):
        ax.set(title=title,xlabel='Epoch'); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output/'comparison.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data_expanded'))
    p.add_argument('--split',type=Path,default=Path('results_highres/splits.json'))
    p.add_argument('--output',type=Path,default=Path('results_optimized'))
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--size',type=int,default=128); p.add_argument('--base',type=int,default=32)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--patience',type=int,default=18)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--experiment',choices=['all']+[e[0] for e in EXPERIMENTS],default='all')
    a=p.parse_args()
    if min(a.epochs,a.batch_size,a.base,a.threads,a.patience)<1 or a.size<16 or a.size%8:
        p.error('Positive parameters required; size must be a multiple of 8 and at least 16.')
    if a.device=='cuda' and not torch.cuda.is_available(): p.error('CUDA is not available. Check your PyTorch installation.')
    torch.set_num_threads(a.threads)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if a.output.exists() and any(a.output.iterdir()): p.error('Output folder is not empty. Choose a new --output to preserve earlier results.')
    datasets,splits=load_data(a.data,a.size,a.split)
    a.output.mkdir(parents=True,exist_ok=True)
    write_json(a.output/'splits.json',splits)
    write_json(a.output/'configuration.json',{'epochs':a.epochs,'batch_size':a.batch_size,'size':a.size,'base':a.base,'seed':a.seed,'device':str(device),'torch_version':str(torch.__version__),'split_sizes':{k:len(v) for k,v in splits.items()},'reference_split':str(a.split),'loss':'0.5 BCE + 0.5 soft Dice','normalization':'GroupNorm','optimizer':'AdamW','scheduler':'ReduceLROnPlateau','patience':a.patience,'threshold_candidates':THRESHOLDS,'training_augmentation':'horizontal flip, affine rotation/scale/translation, brightness/contrast','experiment':a.experiment})
    print(f'Device: {device}; split sizes: {[len(d) for d in datasets]}',flush=True)
    histories={}; summary=[]
    val_loader=DataLoader(datasets[1],batch_size=a.batch_size); test_loader=DataLoader(datasets[2],batch_size=a.batch_size)
    for name,depth,lr in EXPERIMENTS:
        if a.experiment not in ('all',name): continue
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
        if device.type=='cuda': torch.cuda.manual_seed_all(a.seed)
        model=UNet(a.base,depth,normalization=True).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=6,min_lr=lr/100)
        train_loader=DataLoader(datasets[0],batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
        history=[]; best_iou=-1.; best_epoch=0; best_state=None
        for epoch in range(1,a.epochs+1):
            train=run_epoch(model,train_loader,device,opt)[.5]; val=run_epoch(model,val_loader,device)[.5]
            history.append({'epoch':epoch,'learning_rate':opt.param_groups[0]['lr'],**{'train_'+k:v for k,v in train.items()},**{'val_'+k:v for k,v in val.items()}})
            if val['iou']>best_iou:
                best_iou=val['iou']; best_epoch=epoch; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            scheduler.step(val['iou']); write_csv(a.output/f'{name}_history.csv',history)
            print(f'{name} {epoch:03d}/{a.epochs}: val loss={val["loss"]:.4f} IoU={val["iou"]:.4f} lr={opt.param_groups[0]["lr"]:.2g}',flush=True)
            if epoch-best_epoch>=a.patience: print('Early stopping',flush=True); break
        model.load_state_dict(best_state)
        val_metrics=run_epoch(model,val_loader,device,thresholds=THRESHOLDS); threshold=best_threshold(val_metrics)
        write_csv(a.output/f'{name}_thresholds.csv',[{'threshold':t,**m} for t,m in val_metrics.items()])
        test_metrics=run_epoch(model,test_loader,device,thresholds=tuple(sorted({.5,threshold})))
        test=test_metrics[threshold]
        summary.append({'experiment':name,'depth':depth,'learning_rate':lr,'parameters':sum(p.numel() for p in model.parameters()),'best_epoch':best_epoch,'best_val_iou_at_0_5':best_iou,'threshold':threshold,'best_val_iou':val_metrics[threshold]['iou'],**{'test_'+k:v for k,v in test.items()},'test_iou_at_0_5':test_metrics[.5]['iou'],'test_dice_at_0_5':test_metrics[.5]['dice']})
        torch.save({'state_dict':best_state,'base':a.base,'depth':depth,'size':a.size,'threshold':threshold,'normalization':True},a.output/f'{name}.pt')
        plot_predictions(model,datasets[2],splits['test'],device,threshold,a.output,name)
        histories[name]=history; write_csv(a.output/'metrics.csv',summary); comparison(histories,a.output)
    selected=max(summary,key=lambda r:r['best_val_iou'])
    write_json(a.output/'selected_model.json',selected)
    print(f'Selected by validation IoU: {selected["experiment"]}; test IoU={selected["test_iou"]:.4f}',flush=True)

if __name__=='__main__': main()
