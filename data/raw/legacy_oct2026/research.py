#!/usr/bin/env python3
"""Reproduction package: Bundesbank German federal securities, 09/19/26 Oct 2026.
Fixed list of 43 ISIN selected previously by cash-flow quality checks on 09 Oct.
Official monthly source (PDF, pages dated 09, 19 and 26 October):
https://www.bundesbank.de/resource/blob/972754/983aa5d7f1e571c64a7b49d01219d7d9/472B63F073F071307366337C94F8C870/2026-10-data.pdf
Prices on 19,26 Oct transcribed independently from Bundesbank pages; neither
synthetic nor interpolated. Check original statement before journal publication.
Simplifications: coupon dates annual backward from maturity; ACT/365F maturity;
linear discount interpolation; identical security set across dates; T+2 settlement.
"""
import sys
from pathlib import Path
from datetime import date
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import least_squares
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import bund_curve_study as model
model.HERE=ROOT
C0=pd.read_csv(ROOT/'bund_curve_selected_2026-10-09.csv')
SOURCES={
'2026-10-09': list(C0['dirty_price'].astype(float)),
'2026-10-19': [101.649,99.409,101.160,98.688,99.911,104.414,98.186,99.253,98.425,96.913,107.520,97.111,99.923,104.196,95.180,98.689,93.970,93.944,98.715,91.749,98.274,98.942,114.296,90.260,98.703,88.850,96.456,99.276,113.370,87.390,85.930,84.480,92.262,96.053,96.237,94.275,111.048,95.417,95.519,75.230,94.587,72.360,107.928],
'2026-10-26': [101.695,99.463,101.219,98.750,99.985,104.493,98.257,99.337,98.509,97.001,107.612,97.194,99.998,104.269,95.250,98.760,94.043,94.027,98.804,91.851,98.391,99.065,114.436,90.380,98.829,88.980,96.598,99.422,113.545,87.530,86.090,84.650,92.485,96.317,96.537,94.627,111.470,95.827,95.957,75.630,95.067,72.840,108.535]
}
SETTLEMENT={'2026-10-09':'2026-10-13','2026-10-19':'2026-10-21','2026-10-26':'2026-10-28'}
assert all(len(v)==43 for v in SOURCES.values())
# reproducibility: keep original A construction, but recreate date-dependent cashflows.
def matrix_at(day):
    settle=date.fromisoformat(SETTLEMENT[day]);y=np.array(SOURCES[day],float)
    A=[];const=[];maturities=[]
    for _,r in C0.iterrows():
        tm=date.fromisoformat(r.maturity);maturities.append((tm-settle).days/365)
        dates, amounts=model.future_cashflows(tm,float(r.coupon_pct),settle)
        row=np.zeros(model.N); intercept=0.
        for t,amt in zip(dates,amounts):
            c,q=model.factor_loadings(t)
            row+=amt*q;intercept+=amt*c
        A.append(row);const.append(intercept)
    return np.array(A),np.array(const),y,np.array(maturities)

def fit(A,b,y,lam):
    H=A.T@A+lam*model.L
    d=np.linalg.solve(H,A.T@(y-b))
    return H,d

def diagnostics(day):
    A,b,y,maturities=matrix_at(day)
    lam,loocv=model.loocv_lambda(A,b,y)
    H,d=fit(A,b,y,lam); Sinv=np.linalg.inv(H)
    rows=[];curves=[]
    for low in range(10):
        inds=np.where((maturities>=low)&(maturities<low+1))[0]
        if len(inds)==0:continue
        train=np.setdiff1d(np.arange(len(y)),inds)
        U=A[inds];Hminus,dminus=fit(A[train],b[train],y[train],lam)
        G=np.linalg.inv(Hminus)
        t=low+0.5;j=int(round(t/0.5))-1;q=np.eye(model.N)[j]
        vf=float(q@Sinv@q); vm=float(q@G@q)
        M=np.eye(len(inds))-U@Sinv@U.T
        r=y[inds]-b[inds]-U@d
        # invariant 1: Woodbury downdate
        delta_G=Sinv@U.T@np.linalg.solve(M,U@Sinv)
        relative=np.linalg.norm(G-Sinv-delta_G)/max(1e-12,np.linalg.norm(G-Sinv))
        # invariant 2: exact deletion change
        delta_d=-G@U.T@r
        identity=np.linalg.norm((dminus-d)-delta_d)
        # residual certificate: exact C-S in M metric; nonnegative
        observed=float(abs(q@(dminus-d)))
        budget=float(r@np.linalg.solve(M,r))
        certificate=float(np.sqrt(max(0.,vm-vf)*budget))
        if not(np.min(np.linalg.eigvalsh(Hminus))>0 and observed<=certificate*(1+1e-6)+1e-9):
            raise RuntimeError(f'Certificate violation: {day} {low} {observed} {certificate}')
        priced=y[inds]-(b[inds]+U@dminus)
        rows.append({'date':day,'band':f'{low}-{low+1}','n_removed':len(inds),'t_years':t,
                     'lambda':lam,'F':np.sqrt(vm/vf),'variance_added':vm-vf,
                     'eta_max':np.linalg.eigvalsh(U@Sinv@U.T).max(),
                     'F_uniform_bound':1/np.sqrt(1-np.linalg.eigvalsh(U@Sinv@U.T).max()),
                     'shift_D_abs':observed,'shift_bound':certificate,
                     'bound_ratio':certificate/max(observed,1e-12),
                     'heldout_price_RMSE':np.sqrt(np.mean(priced**2)),
                     'max_woodbury_rel_error':relative,'deletion_identity_err':identity,
                     'model_yield_full_pct':-np.log(d[j])/t*100,
                     'model_yield_deleted_pct':-np.log(dminus[j])/t*100})
        if low in (0,8):
            curves.append((low, np.array(d),dminus.copy(),np.array(maturities),np.array(inds)))
    return pd.DataFrame(rows), {'lambda':lam,'loocv':loocv,'full_train_RMSE':np.sqrt(np.mean((b+A@d-y)**2)),
              'min_discount':d.min(),'max_discount':d.max(),'rank':np.linalg.matrix_rank(A),
              'cond_H':np.linalg.cond(H),'maturity0':maturities.min(),'maturitymax':maturities.max()},curves

if __name__=='__main__':
    all_rows=[];date_rows=[];snapshots={}
    for day in SOURCES:
        dg,stats,curves=diagnostics(day);all_rows.append(dg);date_rows.append({'date':day,**stats});snapshots[day]=curves
    out=pd.concat(all_rows,ignore_index=True)
    out.to_csv(ROOT/'results_by_band.csv',index=False,float_format='%.10g')
    dates=pd.DataFrame(date_rows);dates.to_csv(ROOT/'dates_and_lambda.csv',index=False,float_format='%.10g')
    tbl=pd.DataFrame({'isin':C0.isin,'maturity':C0.maturity,'coupon_pct':C0.coupon_pct,**{'dirty_'+k:SOURCES[k] for k in SOURCES}})
    tbl.to_csv(ROOT/'prices_three_dates.csv',index=False,float_format='%.5f')
    print('per date:',dates.to_string(index=False))
    print('\nby band:',out[['date','band','n_removed','F','shift_D_abs','shift_bound','heldout_price_RMSE']].round(5).to_string(index=False))
    print('\ncoverage',len(out),'max residual shift identity',out.deletion_identity_err.max(),'max relative woodbury error',out.max_woodbury_rel_error.max())
    print('rho all count vs F',spearmanr(out.n_removed,out.F))
    print('rho all F vs actual shift',spearmanr(out.F,out.shift_D_abs))
    print('rho all F vs price rmse',spearmanr(out.F,out.heldout_price_RMSE))
    print('rho all certificate vs actual shift',spearmanr(out.shift_bound,out.shift_D_abs))
    # figures
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    fig,ax=plt.subplots(figsize=(9,4.7))
    piv=out.pivot(index='band',columns='date',values='F')
    for day in SOURCES:ax.plot(piv.index,piv[day],marker='o',linewidth=2,label=day)
    ax.set(ylabel='Кратность роста модельного σ: F',xlabel='Удалённый интервал погашений, лет',title='Потеря локальной информативности: три торговые даты')
    ax.grid(alpha=.24);ax.legend(frameon=False,ncol=3)
    fig.tight_layout();fig.savefig(ROOT/'figure_information_loss.png',dpi=185);fig.savefig(ROOT/'figure_information_loss.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8)); colors=['#1575a8','#b97834','#558361']
    for idx,day in enumerate(SOURCES):
        dat=out[out.date==day]
        ax.scatter(dat['F'],dat['shift_D_abs']*10000, s=60,label=day, color=colors[idx],alpha=.85)
    ax.set(xlabel='F: отношение модельных стандартных отклонений',ylabel='Наблюдаемый сдвиг D(t), ×10⁻⁴',title='Рост неопределённости не равен наблюдаемому сдвигу')
    ax.grid(alpha=.2);ax.legend(frameon=False);fig.tight_layout();fig.savefig(ROOT/'figure_F_vs_shift.png',dpi=185);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8))
    for day in SOURCES:
        dat=out[out.date==day]
        ax.scatter(dat['shift_bound']*10000,dat['shift_D_abs']*10000,label=day,s=55)
    ub=max(out.shift_bound.max(),out.shift_D_abs.max())*10000*1.04
    ax.plot([0,ub],[0,ub],linestyle='--',color='#888888',label='граница равенства')
    ax.set(xlabel='Верхняя оценка сдвига D(t), ×10⁻⁴',ylabel='Фактический сдвиг D(t), ×10⁻⁴',title='Проверка апостериорной оценки: 30 сценариев')
    ax.grid(alpha=.2);ax.legend(frameon=False,ncol=2);fig.tight_layout();fig.savefig(ROOT/'figure_certificate.png',dpi=185);plt.close(fig)
    # focus curves, base and deletion for 09
    fig,ax=plt.subplots(figsize=(9,4.8))
    for low,d,dm,mat,inds in snapshots['2026-10-09']:
        y0=-np.log(d)/model.GRID*100; y1=-np.log(dm)/model.GRID*100
        if low==0:ax.plot(model.GRID,y1,label='Без бумаг <1 года',linewidth=2,color='#cb6d29')
        else:ax.plot(model.GRID,y1,label='Без бумаг 8–9 лет',linewidth=2,color='#4382a5')
    ax.plot(model.GRID,y0,label='Все 43 облигации',color='#172c42',linewidth=2.7)
    ax.set(xlabel='Срок до погашения, лет',ylabel='Бескупонная доходность, %',title='Один срез: локальная чувствительность кривой к выпадению данных')
    ax.grid(alpha=.2);ax.legend(frameon=False);fig.tight_layout();fig.savefig(ROOT/'figure_curve_deletion.png',dpi=185);fig.savefig(ROOT/'figure_curve_deletion.pdf');plt.close(fig)
