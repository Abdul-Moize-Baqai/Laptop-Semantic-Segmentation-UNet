"""Train and compare custom U-Net configurations on identical data splits."""
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import UNet

EXPERIMENTS = [('baseline_lr_1e-4',2,1e-4),('baseline_lr_1e-3',2,1e-3),
               ('baseline_lr_1e-2',2,1e-2),('deeper_lr_1e-3',3,1e-3)]

def load_data(root, size, seed):
    records=json.loads((root/'annotations.json').read_text())
    images,masks=[],[]
    for record in records:
        image=Image.open(root/record['image']).convert('RGB').resize((size,size),Image.Resampling.BILINEAR)
        mask=Image.open(root/record['mask']).convert('L').resize((size,size),Image.Resampling.NEAREST)
        images.append(np.asarray(image,dtype=np.float32).transpose(2,0,1)/255)
        masks.append((np.asarray(mask)>127).astype(np.float32)[None])
    x=torch.from_numpy(np.stack(images)); y=torch.from_numpy(np.stack(masks))
    ids=np.random.default_rng(seed).permutation(len(x))
    n_train=round(.70*len(ids)); n_val=(len(ids)-n_train)//2
    groups=[ids[:n_train],ids[n_train:n_train+n_val],ids[n_train+n_val:]]
    return [TensorDataset(x[g],y[g]) for g in groups], {name:[records[i]['image'] for i in g] for name,g in zip(('train','validation','test'),groups)}

def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    totals=np.zeros(5); loss_fn=nn.BCEWithLogitsLoss()
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in loader:
            if optimizer is not None:
                flip = torch.rand(x.shape[0]) < .5
                x[flip] = x[flip].flip(-1); y[flip] = y[flip].flip(-1)
            x=x.to(device,memory_format=torch.channels_last); y=y.to(device)
            logits=model(x); loss=loss_fn(logits,y)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            pred=logits.detach()>=0; truth=y.bool()
            tp=(pred & truth).sum().item(); fp=(pred & ~truth).sum().item(); fn=(~pred & truth).sum().item()
            totals += [loss.item()*y.numel(),y.numel(),tp,fp,fn]
    loss,n,tp,fp,fn=totals
    return {'loss':loss/n,'accuracy':1-(fp+fn)/n,'iou':tp/max(tp+fp+fn,1),'dice':2*tp/max(2*tp+fp+fn,1)}

def plot_predictions(model, data, device, path):
    model.eval(); x,y=data.tensors; count=min(3,len(x))
    with torch.no_grad():
        pred=(model(x[:count].to(device,memory_format=torch.channels_last)).sigmoid()>=.5).cpu().numpy()
    fig,axes=plt.subplots(count,3,figsize=(8,2.7*count),squeeze=False)
    for i in range(count):
        for j,(arr,title) in enumerate(zip((x[i].permute(1,2,0),y[i,0],pred[i,0]),('Input image','Ground truth','Prediction'))):
            axes[i,j].imshow(arr,cmap='gray' if j else None,vmin=0 if j else None,vmax=1 if j else None)
            axes[i,j].set_title(title); axes[i,j].axis('off')
    fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)

def comparison(histories, output):
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for name,history in histories.items():
        label=name.replace('_',' ')
        axes[0].plot([h['epoch'] for h in history],[h['val_loss'] for h in history],label=label)
        axes[1].plot([h['epoch'] for h in history],[h['val_iou'] for h in history],label=label)
    for ax,title in zip(axes,('Validation BCE loss','Validation IoU')):
        ax.set(title=title,xlabel='Epoch'); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output/'comparison.png',dpi=150); plt.close(fig)

def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data')); p.add_argument('--output',type=Path,default=Path('results'))
    p.add_argument('--epochs',type=int,default=20); p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--size',type=int,default=64); p.add_argument('--base',type=int,default=16)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    a=p.parse_args()
    if a.epochs<1 or a.size<16 or a.batch_size<1 or a.base<1: p.error('Invalid training configuration.')
    torch.set_num_threads(a.threads)
    device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    a.output.mkdir(parents=True,exist_ok=True)
    datasets,splits=load_data(a.data,a.size,a.seed)
    (a.output/'splits.json').write_text(json.dumps(splits,indent=2)+'\n')
    (a.output/'configuration.json').write_text(json.dumps({'epochs':a.epochs,'batch_size':a.batch_size,'size':a.size,'base':a.base,'seed':a.seed,'device':str(device),'torch_version':torch.__version__,'threshold':0.5,'training_augmentation':'random horizontal flip','split_sizes':{k:len(v) for k,v in splits.items()}},indent=2)+'\n')
    histories={}; summary=[]
    val_loader=DataLoader(datasets[1],batch_size=a.batch_size); test_loader=DataLoader(datasets[2],batch_size=a.batch_size)
    print(f'Device: {device}; split sizes: {[len(d) for d in datasets]}',flush=True)
    for name,depth,lr in EXPERIMENTS:
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
        model=UNet(a.base,depth).to(device,memory_format=torch.channels_last)
        opt=torch.optim.Adam(model.parameters(),lr=lr)
        train_loader=DataLoader(datasets[0],batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
        history=[]; best_iou=-1; best_epoch=0; best_state=None
        for epoch in range(1,a.epochs+1):
            train=run_epoch(model,train_loader,device,opt); val=run_epoch(model,val_loader,device)
            history.append({'epoch':epoch,**{'train_'+k:v for k,v in train.items()},**{'val_'+k:v for k,v in val.items()}})
            if val['iou']>best_iou:
                best_iou=val['iou']; best_epoch=epoch; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print(f'{name} {epoch:02d}/{a.epochs}: loss={val["loss"]:.4f} IoU={val["iou"]:.4f}',flush=True)
        model.load_state_dict(best_state)
        test=run_epoch(model,test_loader,device)
        summary.append({'experiment':name,'depth':depth,'learning_rate':lr,'parameters':sum(p.numel() for p in model.parameters()),'best_epoch':best_epoch,'best_val_iou':best_iou,**{'test_'+k:v for k,v in test.items()}})
        histories[name]=history
        write_csv(a.output/f'{name}_history.csv',history)
        torch.save({'state_dict':best_state,'base':a.base,'depth':depth,'size':a.size,'threshold':.5},a.output/f'{name}.pt')
        plot_predictions(model,datasets[2],device,a.output/f'{name}_predictions.png')
        write_csv(a.output/'metrics.csv',summary); comparison(histories,a.output)
    print('Completed all experiments.',flush=True)

if __name__=='__main__': main()
