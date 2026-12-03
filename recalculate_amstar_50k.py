import os
os.environ['OPENBLAS_NUM_THREADS']='4'
import numpy as np, hashlib, sys, csv
from collections import defaultdict
from pathlib import Path
from openpyxl import load_workbook
if len(sys.argv) != 3:
    raise SystemExit('Usage: python recalculate_amstar_50k.py DATASET.xlsx OUTPUT_DIRECTORY')
src=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
B=50000; seed=20261126
w=load_workbook(src, read_only=True, data_only=True)
try:
    raw=list(w['Included_records'].iter_rows(min_col=1,max_col=14,values_only=True))
finally:
    w.close()
names=['ChatGPT 5.2','ChatGPT 5.3','ChatGPT 5.4','ChatGPT 5.5','DeepSeek V3.2','DeepSeek V4.0 Pro','Claude Sonnet 4.6','Human–AI']
g=defaultdict(list)
for r in raw[1:]:g[(int(r[0]),int(r[1]))].append(r)
keys=sorted(g); assert len(keys)==176
labels={'Y':0,'N':1,'N/A':2,'NA':2}; cls=['Yes','No','NA']
assert all(sorted(int(x[2][1:]) for x in g[k])==list(range(1,12)) for k in keys)
a=np.array([[[labels[x[3]]]+[labels[v] for v in x[6:14]] for x in sorted(g[k],key=lambda x:int(x[2][1:]))] for k in keys]); assert a.shape==(176,11,9)
ref=a[:,:,0]; pred=a[:,:,1:]; ok=pred==ref[:,:,None]; prod=np.array([k[0] for k in keys]); assert np.bincount(ref.ravel()).tolist()==[1076,718,142]; assert ok.sum((0,1)).tolist()==[1705,1737,1753,1760,1597,1687,1648,1822]
longkeys={(2,21),(2,23),(3,14),(5,13),(6,8)}; assert longkeys.issubset(keys); keep=np.array([k not in longkeys for k in keys]); assert keep.sum()==171
# Draw whole review frequencies within each product. Equivalent to sampling reviews with replacement.
def weights(p):
 rng=np.random.default_rng(seed); W=np.empty((B,len(p)),np.float32)
 for j in sorted(set(p)):
  ix=np.flatnonzero(p==j); W[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=B)
 assert np.all(W.sum(1)==len(p)); return W
W=weights(prod); WL=weights(prod[keep]); print('Validated 176 reviews and generated 50,000 stratified draws.',flush=True)
def div(x,y):
 x,y=np.broadcast_arrays(x,y); return np.divide(x,y,out=np.full(x.shape,np.nan,dtype=float),where=y!=0)
def triple(p,b):return [float(p),*map(float,np.nanpercentile(b,[2.5,97.5]))]
def agg(x,weights):return x.sum(axis=0).astype(float),(weights@x.reshape(len(x),-1).astype(np.float32)).reshape((B,)+x.shape[1:]).astype(float)
def cms(r,p):return np.stack([np.stack([((r==i)&(p==j)).sum(1) for j in range(3)],axis=-1) for i in range(3)],axis=-2)
def met(c):
 n=c.sum((-2,-1)); t=c.sum(-1); s=c.sum(-2); d=np.diagonal(c,axis1=-2,axis2=-1); acc=div(d.sum(-1),n); pe=div((t*s).sum(-1),n*n); f=div(2*d,t+s); pp=div(d,s); sen=div(d,t); spec=div(n[...,None]-t-s+d,n[...,None]-t); mcc=div(d.sum(-1)*n-(t*s).sum(-1),np.sqrt((n*n-(s*s).sum(-1))*(n*n-(t*t).sum(-1)))); pooled=div(t+s,2*n[...,None]); pac=(pooled*(1-pooled)).sum(-1)/2
 app=div(d[...,:2].sum(-1),t[...,:2].sum(-1)); wrongna=c[...,:2,2].sum(-1); cov=1-div(wrongna,t[...,:2].sum(-1)); covered=div(d[...,:2].sum(-1),t[...,:2].sum(-1)-wrongna); binacc=div(c[...,0,0]+c[...,1:,1:].sum((-2,-1)),n)
 return {'Accuracy':acc,'Macro-F1':np.mean(f,axis=-1),'Cohen kappa':div(acc-pe,1-pe),'MCC':mcc,'Gwet AC1':div(acc-pac,1-pac),'Applicable accuracy':app,'Coverage':cov,'Covered accuracy':covered,'Abstention rate':1-cov,'Binary accuracy':binacc,'Binary gain (pp)':100*(binacc-acc),'Weighted F1':div((f*t).sum(-1),n),'Macro-F1 Y and N':f[...,:2].mean(-1),'Sensitivity':sen,'Specificity':spec,'PPV':pp,'F1':f,'Wrong NA':wrongna}
def bm(c):
 tp=c[...,0,0]; fn=c[...,0,1:].sum(-1); fp=c[...,1:,0].sum(-1); tn=c[...,1:,1:].sum((-2,-1)); n=tp+fn+fp+tn; po=div(tp+tn,n); pe=div((tp+fn)*(tp+fp)+(tn+fp)*(tn+fn),n*n); return [po,div(tp,tp+fn),div(tn,tn+fp),div(tp,tp+fp),div(tn,tn+fn),div(2*tp,2*tp+fn+fp),div(po-pe,1-pe)]
main=[]; bounds=[]; per=[]; binary=[]; binmetrics=[]; applicable=[]; review=[]; item=[]; byproduct=[]; long=[]; confusion=[]; results=[]
metricnames=['Accuracy','Macro-F1','Cohen kappa','MCC','Gwet AC1']
for i,name in enumerate(names):
 c=cms(ref,pred[:,:,i]); p,b=agg(c,W); m,mb=met(p),met(b); count=ok[:,:,i].sum(1); rbin=np.stack([count==11,(count>=9)&(count<=10),count<9],axis=1); rp,rb=agg(rbin,W); rr=rp/176; rrb=rb/176; results.append((m,mb,rr,rrb))
 main.append([name,int(np.trace(p)),*[v for k in metricnames for v in triple(m[k],mb[k])],*triple(rr[0],rrb[:,0])])
 for k in metricnames+['Applicable accuracy','Binary accuracy','Weighted F1','Macro-F1 Y and N']:bounds.append([name,k,*triple(m[k],mb[k])])
 bounds.append([name,'All 11 items exact',*triple(rr[0],rrb[:,0])])
 for j,cl in enumerate(cls):
  per.append([name,cl,int(p[j].sum()),*[v for k in ['Sensitivity','Specificity','PPV','F1'] for v in triple(m[k][j],mb[k][:,j])]])
  confusion.append([name,cl,*map(int,p[j]),int(p[j].sum())])
 binary.append([name,*triple(m['Accuracy'],mb['Accuracy']),*triple(m['Binary accuracy'],mb['Binary accuracy']),*triple(m['Binary gain (pp)'],mb['Binary gain (pp)']),int(p[0,0]),int(p[0,1:].sum()),int(p[1:,0].sum()),int(p[1:,1:].sum())])
 binmetrics.append([name,*[v for x,y in zip(bm(p),bm(b)) for v in triple(x,y)]])
 applicable.append([name,1794,int(m['Wrong NA']),*[v for k in ['Applicable accuracy','Coverage','Covered accuracy','Abstention rate'] for v in triple(m[k],mb[k])]])
 for j,cl in enumerate(['Full: 11/11','High: 9–10/11','Lower: 0–8/11']):review.append([name,cl,int(rp[j]),*triple(rr[j],rrb[:,j])])
 ip,ib=agg(ok[:,:,i],W)
 for j in range(11):item.append([name,f'A{j+1}',176,int(ip[j]),*triple(ip[j]/176,ib[:,j]/176)])
 for j in range(1,7):
  mask=prod==j; q=ok[mask,:,i].sum(1); n=int(mask.sum()); byproduct.append([j,name,n,n*11,int(q.sum()),*triple(q.sum()/(n*11),(W[:,mask]@q.astype(np.float32))/(n*11))])
 lp,lb=agg(c[keep],WL); lm,lmb=met(lp),met(lb); lrp,lrb=agg((count[keep]==11),WL)
 long.append([name,171,1881,int(np.trace(lp)),*[v for k in metricnames for v in triple(lm[k],lmb[k])],*triple(lrp/171,lrb/171),100*(lm['Accuracy']-m['Accuracy'])])
 print(name,main[-1][2:5],flush=True)
pairs=[]; paired_extra=[]; itemdiff=[]
for i,j in [(0,1),(1,2),(2,3),(4,5)]+[(i,7) for i in range(7)]:
 aok,bok=ok[:,:,i],ok[:,:,j]; pos=(~aok&bok).sum(1); neg=(aok&~bok).sum(1); wrong=(~aok&~bok&(pred[:,:,i]!=pred[:,:,j])).sum(1); flips=(pred[:,:,i]!=pred[:,:,j]).sum(1); both=(aok&bok).sum(1); base=aok.sum(1); rd=bok.all(1).astype(int)-aok.all(1).astype(int); p,b=agg(np.stack([pos,neg,wrong,flips,both,base,rd],1),W); pp,pn,pw,pf,pboth,pbase,prd=p; bp,bn,bw,bf,bb,bas,br=b.T
 label=f'{names[i]} → {names[j]}' if j!=7 else f'Human–AI vs {names[i]}'
 pairs.append([label,int(pp),int(pn),int(pw),int(pf),*triple(pf/1936,bf/1936),*triple(pp-pn,bp-bn),*triple(100*(pp-pn)/1936,100*(bp-bn)/1936),*triple(pboth/pbase,div(bb,bas)),*triple(pp/pn,div(bp,bn)),*triple(100*prd/176,100*br/176),int((bn==0).sum())])
 m1,b1,r1,rb1=results[i]; m2,b2,r2,rb2=results[j]
 for k in metricnames+['Applicable accuracy']:paired_extra.append([label,k,*triple(100*(m2[k]-m1[k]),100*(b2[k]-b1[k]))])
 paired_extra.append([label,'All 11 items exact',*triple(100*(r2[0]-r1[0]),100*(rb2[:,0]-rb1[:,0]))])
 p0,b0=agg(bok.astype(int)-aok.astype(int),W)
 for k in range(11):itemdiff.append([label,f'A{k+1}',*triple(100*p0[k]/176,100*b0[:,k]/176)])
assert [row[1] for row in main]==[1705,1737,1753,1760,1597,1687,1648,1822]; assert all(abs(row[7]-100*(row[4]-row[1]))<1e-8 for row in binary)
print('Writing results.',flush=True)
def hdr3(k):return [k,k+' lower 95%',k+' upper 95%']
def sheet(name,headers,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(headers); writer.writerows(rows)
methods=[['Source workbook',src.name],['Source SHA-256',hashlib.sha256(src.read_bytes()).hexdigest()],['Source sheet','Included_records (raw values copied unchanged)'],['Primary dataset','176 reviews; 1,936 item judgments; 10 prompt-development reviews excluded upstream'],['Models','Seven LLMs and Human–AI; source model labels retained in raw sheet'],['Reference categories','Yes 1,076; No 718; NA 142'],['Strata sizes','P1–P6: 16, 28, 25, 48, 48, 11'],['Resampling','Nonparametric stratified review-cluster bootstrap; sample reviews with replacement within each product, preserving stratum sizes, all 11 items and all paired labels'],['Replicates',B],['Random seed',seed],['CI','Percentile 2.5th / 97.5th; no multiplicity adjustment'],['Primary metrics','Exact three-class agreement, macro-F1, nominal Cohen kappa, multiclass MCC, unweighted nominal two-rater Gwet AC1'],['Class metrics','One-versus-rest; undefined ratios excluded from percentile calculations if present'],['Binary sensitivity','Yes vs No/NA; same 176 reviews; paired gain = binary minus three-class accuracy, percentage points'],['Applicable sensitivity','Reference Yes/No only; NA predictions counted as incorrect; denominator varies across resamples'],['Abstention sensitivity','On reference-applicable items, predicted NA treated as abstention; coverage and accuracy among covered jointly reported'],['Long-input sensitivity','Post-hoc exclusion of P2:21,23; P3:14; P5:13; P6:8. All five in primary set. 171 reviews, 1,881 items; strata 16,26,24,48,47,10. Historical truncation status requires author confirmation.'],['Long-input CI','Separate 50,000-resample stratified bootstrap within 171-review population. Difference from full-set accuracy descriptive only.'],['Paired comparisons','4 model transitions and Human–AI vs each of 7 LLMs; common draws; OR = positive/negative flips; no McNemar p-values'],['Pilot sensitivity','All-186 analysis omitted per revised plan; original 10 pilot records not in source sheet'],['Verification','All eight primary exact-match counts and reference counts match source; 176 × 11 complete ratings. Does not establish model endpoint provenance or reference consensus procedure.'],['Resources','Token/cost/energy analyses not changed; source does not contain resource records.']]
sheet('Methods',['Field','Specification'],methods)
h=['Model','Correct n']+sum([hdr3(k) for k in metricnames+['Full review accuracy']],[])
sheet('Main_50k', h, main)
sheet('Bootstrap_bounds_50k', ['Model', 'Measure', 'Point estimate', 'Lower 95%', 'Upper 95%'], bounds)
sheet('Per_class_50k', ['Model', 'Class', 'Reference n'] + sum([hdr3(k) for k in ['Sensitivity', 'Specificity', 'PPV', 'F1']], []), per)
sheet('Confusion_3class', ['Model', 'Reference class', 'Predicted Yes', 'Predicted No', 'Predicted NA', 'Reference n'], confusion)
sheet('Review_level_50k', ['Model', 'Category', 'Reviews n', *hdr3('Proportion')], review)
sheet('Item_level_50k', ['Model', 'AMSTAR item', 'Reviews', 'Correct n', *hdr3('Accuracy')], item)
sheet('Product_level_50k', ['Product', 'Model', 'Reviews', 'Items', 'Correct n', *hdr3('Accuracy')], byproduct)
sheet('Binary_sensitivity_50k', ['Model', *hdr3('Three-class accuracy'), *hdr3('Binary accuracy'), *hdr3('Gain (pp)'), 'TP', 'FN', 'FP', 'TN'], binary)
sheet('Binary_metrics_50k', ['Model'] + sum([hdr3(k) for k in ['Accuracy', 'Sensitivity', 'Specificity', 'PPV', 'NPV', 'F1', 'Cohen kappa']], []), binmetrics)
sheet('Applicable_abstention_50k', ['Model', 'Applicable n', 'Wrong NA n'] + sum([hdr3(k) for k in ['Applicable accuracy', 'Coverage', 'Covered accuracy', 'Abstention rate']], []), applicable)
sheet('Exclude_5_long_50k', ['Model', 'Reviews', 'Items', 'Correct n'] + sum([hdr3(k) for k in metricnames + ['Full review accuracy']], []) + ['Accuracy change vs 176 (pp)'], long)
sheet('Excluded_reviews', ['Product', 'Review ID', 'Reason'], [[p, r, 'Flagged for input-length restriction'] for p, r in sorted(longkeys)])
sheet('Paired_comparisons_50k', ['Comparison', 'Positive flips', 'Negative flips', 'Wrong-to-wrong flips', 'All changed labels', *hdr3('Flip rate'), *hdr3('Net positive flips'), *hdr3('Accuracy difference (pp)'), *hdr3('BTC'), *hdr3('Matched OR'), *hdr3('Full review difference (pp)'), 'Resamples with zero negative flips'], pairs)
sheet('Paired_other_metrics_50k', ['Comparison', 'Measure', 'Difference ×100', 'Lower 95%', 'Upper 95%'], paired_extra)
sheet('Item_paired_50k', ['Comparison', 'AMSTAR item', *hdr3('Accuracy difference (pp)')], itemdiff)
print('LONG',[(r[0],r[4],r[5],r[6],r[-1]) for r in long]); print('BINARY',[(r[0],r[4:10]) for r in binary]);print('PAIR',[(r[0],r[11:14],r[-1]) for r in pairs])
