import os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'inputs','colours')+'/'
def load(p, top_only=False):
    a=np.asarray(Image.open(D+p).convert('RGB')).astype(int)
    return a[:, :640] if top_only else a
def sat_centre(a):
    mx=a.max(2); mn=a.min(2); s=(mx-mn)
    s[:, :60]=0; s[:, -60:]=0
    y,x=np.unravel_index(np.argmax(s),s.shape); return y,x
def bright_centre(a, ref):
    return ref
def crop(a,c,h=40):
    y,x=c; return a[max(0,y-h):y+h, max(0,x-h):x+h].astype(np.uint8)
train=[load(f'train_ep{i}.png') for i in [0,1,3,4,5,6]]
tc=[crop(a,sat_centre(a)) for a in train]
red=load('test_red.png',True); rc=sat_centre(red)
tests=[('red*','test_red.png'),('green','test_cubegreen.png'),('yellow','test_cubeyellow.png'),('blue','test_cubeblue.png'),('gray','test_cubegray.png')]
te=[crop(load(f,True),rc) for _,f in tests]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
fig,axs=plt.subplots(1,6,figsize=(7.2,1.45),gridspec_kw=dict(wspace=0.06))
for k,ax in enumerate(axs):
    ax.imshow(tc[k],interpolation='bicubic'); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Training cubes with random colours (top camera, zoomed)",fontsize=11,y=1.02)
fig.savefig(os.path.dirname(os.path.abspath(__file__))+"/../poster/figures/cube_colours.png",dpi=220,bbox_inches='tight',transparent=True)
