import os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
im=Image.open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'inputs','detector_events_comparison.png')).convert('RGB')
def tile(k): x0=k*320; return np.asarray(im.crop((x0+40,525,x0+280,675)))
a,b=tile(1),tile(2)
def centroid(t):
    r=(t[...,0]>180)&(t[...,1]<90)&(t[...,2]<90); y,x=np.nonzero(r); return x.mean(),y.mean()
pa=centroid(a)
Y0,Y1,X0,X1=68,132,20,230
a2,b2=a[Y0:Y1,X0:X1],b[Y0:Y1,X0:X1]; pa=(pa[0]-X0,pa[1]-Y0)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
fig,axs=plt.subplots(2,1,figsize=(3.4,2.75),gridspec_kw=dict(hspace=0.28))
for ax,t,title in [(axs[0],a2,"step 40: before the move"),(axs[1],b2,"step 41: jump detected → reset")]:
    ax.imshow(t,interpolation='bicubic'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title,fontsize=10.5,pad=3)
axs[1].add_patch(Circle(pa,7,fill=False,ec='white',ls='--',lw=1.3))
axs[1].text(pa[0]+10,pa[1]+16,'before',color='white',fontsize=9)
fig.savefig(os.path.dirname(os.path.abspath(__file__))+"/../poster/figures/detector_frames_v.png",dpi=220,bbox_inches='tight',transparent=True)
