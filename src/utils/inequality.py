import pandas as pd
import numpy as np

def gini2(x, w=None):
    # Array indexing requires reset indexes.
    x = pd.Series(x).reset_index(drop=True)
    if w is None:
        w = np.ones_like(x)
    w = pd.Series(w).reset_index(drop=True)
    n = x.size
    wxsum = sum(w * x)
    wsum = sum(w)
    sxw = np.argsort(x)
    sx = x[sxw] * w[sxw]
    sw = w[sxw]
    pxi = np.cumsum(sx) / wxsum
    pci = np.cumsum(sw) / wsum
    g = 0.0
    for i in np.arange(1, n):
        g = g + pxi.iloc[i] * pci.iloc[i - 1] - pci.iloc[i] * pxi.iloc[i - 1]
    return g

def CV(df,label):
    x = df[label].values
    cv = np.std(x, axis=0) / np.mean(x)
    return cv

def PR(df,label,ps):
    mean = df[label].mean()
    median = df[label].median()
    quntiles = df[label].quantile(ps).values
    mean_PR, median_PR = quntiles/mean,quntiles/median
    return mean_PR, median_PR
    
def draw_lorenz(values,ax=None,**kwgs):
    npdata=np.cumsum(np.sort(values))
    data=npdata*1.0/(npdata[-1])
    xvalue=np.arange(0,1+1/npdata.size,1/npdata.size)
    # print(xvalue,data)
    # print (len(xvalue),len(data))
    if(ax==None):
        ax=plt.gca()
    ax.plot(xvalue[:len(data)],data,**kwgs)#plot the real contribution