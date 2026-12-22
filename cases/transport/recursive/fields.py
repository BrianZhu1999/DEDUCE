"""Split-local differentiations and separable weak integrals on observed fields."""
import json
import math
from collections.abc import Mapping
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial
import torch
from .expressions import (canonicalize_linear_derivatives, is_diff, is_time_diff)


def erode_quality_mask(mask,radii,axes):
    """Reliable support for already-differentiated public fields, not geometry."""
    from scipy.ndimage import minimum_filter
    if not isinstance(radii,Mapping) or set(radii)-set(axes):
        raise ValueError('Precomputed derivative radii must map known spatial axes')
    shape=[1]*np.ndim(mask)
    for index,axis in enumerate(axes):
        radius=radii.get(axis,0)
        if isinstance(radius,bool) or int(radius)!=radius or int(radius)<0:
            raise ValueError('Precomputed derivative radii must be nonnegative integers')
        shape[len(shape)-len(axes)+index]=2*int(radius)+1
    return minimum_filter(np.asarray(mask,dtype=np.uint8),size=shape,mode='constant',cval=0).astype(bool)

def compact_weights(coords, width, count, max_order):
    n=len(coords)
    if n==1:return [np.ones((1,1))]+[np.zeros((1,1)) for _ in range(max_order)]
    width=min(max(width,11), n if n%2 else n-1)
    if width<9:raise ValueError('At least nine observations per differentiated axis required')
    half=width//2;centers=np.unique(np.linspace(half,n-half-1,count).astype(int))
    spacing=float(coords[1]-coords[0]);z=np.linspace(-1,1,width)
    poly=Polynomial([1,0,-1])**6
    g,gw=np.polynomial.legendre.leggauss(12)
    weights=np.zeros((max_order+1,width))
    for interval in range(width-1):
        points=(z[interval+1]+z[interval])/2+(z[interval+1]-z[interval])/2*g
        qw=(z[interval+1]-z[interval])/2*gw
        first=max(0,min(interval-3,width-9));inds=np.arange(first,first+9)
        basis=np.ones((len(points),9))
        for j,index in enumerate(inds):
            for other in inds:
                if other!=index:basis[:,j]*=(points-z[other])/(z[index]-z[other])
        for k in range(max_order+1):weights[k,inds]+=((qw*poly.deriv(k)(points))[:,None]*basis).sum(0)
    mats=[]
    for k in range(max_order+1):
        mat=np.zeros((len(centers),n));local=weights[k]/weights[0].sum()/(half*spacing)**k
        for i,c in enumerate(centers):mat[i,c-half:c+half+1]=local
        mats.append(mat)
    return mats

def periodic_weights(coords,kmax,max_order):
    n=len(coords);L=float(coords[1]-coords[0])*n;xx=coords-coords[0]
    mats=[]
    for order in range(max_order+1):
        rows=[np.ones(n) if order==0 else np.zeros(n)]
        for k in range(1,min(kmax,n//2-1)+1):
            phase=2*np.pi*k*xx/L+order*np.pi/2
            factor=(2*np.pi*k/L)**order
            rows.extend((factor*np.cos(phase),factor*np.sin(phase)))
        mats.append(np.array(rows)/n)
    return mats

def load_blocks(folder,device,manifold=True,energy=1-1e-12,kmax=4,weak_rows=0,
                weak_rows_list=None,weak_row_seed=0,weak_width_list=None):
    folder=Path(folder);meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    npz=np.load(folder/'observations.npz');axes=meta['spatial_axes']
    fields=[f['name'] for f in meta['fields']];blocks=[];audit=[]
    for split in ('train','validation'):
        desc=meta['splits'][split]
        trajectories=desc.get('trajectories',range(npz['field_'+fields[0]].shape[0]))
        bounds=desc.get('time_indices',[0,len(npz['t'])]);sl=slice(*bounds)
        for trajectory in trajectories:
            arrays={name:np.array(npz['field_'+name][trajectory,sl],dtype=np.float64) for name in fields}
            observation_mask = None
            if 'observation_mask' in npz.files:
                observation_mask = np.array(npz['observation_mask'][trajectory,sl],dtype=np.float64)
                expected_shape = next(iter(arrays.values())).shape
                if observation_mask.shape != expected_shape:
                    raise ValueError(f'observation_mask shape {observation_mask.shape} != field shape {expected_shape}')
            valid_mask = None
            mask_key = meta.get('spatial_mask_key', 'valid_mask')
            if 'spatial_mask_key' in meta and mask_key not in npz.files:
                raise ValueError('Declared public geometry mask is missing')
            if mask_key in npz.files:
                valid_mask = np.asarray(npz[mask_key])
                full_shape = npz['field_'+fields[0]].shape
                if valid_mask.shape == full_shape:
                    valid_mask = valid_mask[trajectory,sl]
                elif valid_mask.shape == full_shape[1:]:
                    valid_mask = valid_mask[sl]
            quality_mask=None
            quality_key=meta.get('quality_mask_key')
            if quality_key is not None:
                if quality_key not in npz.files:
                    raise ValueError('Declared public measurement quality mask is missing')
                quality_mask=np.asarray(npz[quality_key])
                full_shape=npz['field_'+fields[0]].shape
                if quality_mask.shape==full_shape:
                    quality_mask=quality_mask[trajectory,sl]
                elif quality_mask.shape==full_shape[1:]:
                    quality_mask=quality_mask[sl]
            coords={'t':np.array(npz['t'][sl]),**{a:np.array(npz[a]) for a in axes}}
            if manifold and split=='train' and quality_mask is None:
                for name,value in arrays.items():
                    q=torch.as_tensor(value.reshape(len(value),-1),device=device,dtype=torch.float64)
                    # Snapshot Gram eigensystem is small even for volumetric fields.
                    gram=q@q.T
                    try:
                        ev,U=torch.linalg.eigh(gram)
                        backend='torch_eigh'
                    except torch.linalg.LinAlgError:
                        # Static material fields give repeated zero eigenvalues.
                        # The small CPU Gram solve preserves the same projection.
                        values,vectors=np.linalg.eigh(gram.cpu().numpy())
                        ev=torch.as_tensor(values,device=device);U=torch.as_tensor(vectors,device=device)
                        backend='numpy_eigh_fallback'
                    ev=ev.clamp_min(0).flip(0);U=U.flip(1)
                    if ev.sum()>0:
                        rank=min(int(torch.searchsorted(torch.cumsum(ev,0)/ev.sum(),energy))+1,len(ev))
                        projected=U[:,:rank]@(U[:,:rank].T@q)
                        error=float(torch.linalg.norm(projected-q)/torch.linalg.norm(q))
                        arrays[name]=projected.cpu().numpy().reshape(value.shape)
                        audit.append({'field':name,'trajectory':int(trajectory),'rank':rank,'snapshots':len(value),'relative_projection_error':error,'eigensolver':backend})
            arrays['1']=np.ones_like(next(iter(arrays.values())))
            row_scales = list(dict.fromkeys(int(s) for s in (weak_rows_list or []) or [weak_rows]))
            width_scales = [int(s) for s in (weak_width_list or [])]
            if not width_scales:
                width_scales = [None] * len(row_scales)
            elif len(width_scales) == 1 and len(row_scales) > 1:
                width_scales = width_scales * len(row_scales)
            elif len(width_scales) != len(row_scales):
                raise ValueError('weak_width_list must have one width or one width per weak-row scale')
            for scale, width in zip(row_scales, width_scales):
                block=Block(arrays,coords,axes,meta['boundary'],device,split,kmax,scale,
                            observation_mask=observation_mask,
                            valid_mask=valid_mask,
                            quality_mask=quality_mask,
                            weak_center_counts=meta.get('weak_center_counts'),
                            weak_row_seed=weak_row_seed,weak_width=meta.get('weak_width',width))
                block.independent_group_id = meta.get('trajectory_group_ids', {}).get(str(trajectory), 'trajectory:' + str(trajectory))
                block.observation_metadata=meta
                block.parameters=dict(meta.get('parameters',{}))
                blocks.append(block)
    return meta,blocks,audit

class Block:
    def __init__(self,fields,coords,axes,boundary,device,split,kmax=4,weak_rows=0,
                 observation_mask=None,weak_row_seed=0,weak_width=None,valid_mask=None,
                 quality_mask=None,weak_center_counts=None):
        self.observation_metadata={}
        self.coords=coords;self.axes=['t',*axes];self.shape=next(iter(fields.values())).shape
        self.device=device;self.split=split;self.boundary=boundary;self.stencils={}
        self.finite_difference_width=11
        self.quality_mask=None
        self.quality_support_rows=None
        self.quality_eligible_rows=None
        self.quality_selection_audit=None
        self.quality_derivative_audits={}
        self._quality_path_cache={}
        if quality_mask is not None:
            try:
                reliability=np.broadcast_to(np.asarray(quality_mask),self.shape)
            except ValueError as error:
                raise ValueError('quality_mask must match spatial or complete field shape') from error
            if not np.isfinite(reliability).all() or not np.all((reliability==0)|(reliability==1)):
                raise ValueError('quality_mask must be a finite binary measurement reliability mask')
            self.quality_mask=torch.as_tensor(np.array(reliability,copy=True).reshape(-1,1),
                                              device=device,dtype=torch.bool)
        if weak_center_counts is not None and not isinstance(weak_center_counts,Mapping):
            raise ValueError('weak_center_counts must map coordinate names to counts or all')
        if weak_center_counts is not None and set(weak_center_counts)-set(coords):
            raise ValueError('weak_center_counts names an unknown coordinate')
        self.valid_mask = None
        if valid_mask is not None:
            try:
                geometry = np.broadcast_to(np.asarray(valid_mask), self.shape)
            except ValueError as error:
                raise ValueError('valid_mask must match spatial or complete field shape') from error
            if not np.isfinite(geometry).all() or not np.all((geometry == 0) | (geometry == 1)):
                raise ValueError('valid_mask must be a finite binary geometry mask')
            self.valid_mask = torch.as_tensor(np.array(geometry, copy=True).reshape(-1,1),
                                             device=device,dtype=torch.bool)
        self.observation_mask = (torch.as_tensor(observation_mask.reshape(-1,1),device=device,
                               dtype=torch.float64) if observation_mask is not None else None)
        self.observation_fraction = (float(observation_mask.mean())
                                     if observation_mask is not None else 1.0)
        self.full_observation = observation_mask is None or bool(np.all(observation_mask == 1))
        self.fields={k:torch.as_tensor(v.reshape(-1,1),device=device,dtype=torch.float64) for k,v in fields.items()}
        self.weights=[]
        for axis,coord in coords.items():
            default_count=min(8,max(3,len(coord)//4)) if axis=='t' else (24 if len(axes)==1 else 6)
            count=(weak_center_counts or {}).get(axis,default_count)
            if count=='all':count=len(coord)
            if isinstance(count,bool) or int(count)!=count or int(count)<1:
                raise ValueError('Each weak center count must be a positive integer or all')
            count=int(count)
            width=weak_width.get(axis) if isinstance(weak_width,Mapping) else (None if axis=='t' else weak_width)
            if axis=='t':ww=compact_weights(coord,width if width is not None else 31,count,2)
            elif len(axes)==1 or boundary.get(axis)!='periodic':
                default_width=max(13,int(.3*len(coord))//2*2+1)
                ww=compact_weights(coord,width if width is not None else default_width,count,4)
            else:ww=periodic_weights(coord,kmax,4)
            self.weights.append([torch.as_tensor(w,device=device,dtype=torch.float64) for w in ww])
        self.full_rows=int(np.prod([w[0].shape[0] for w in self.weights]))
        self.row_indices=None
        if weak_rows and self.full_rows>weak_rows and self.quality_mask is None:
            # Fixed stratified quadrature selection depends only on dimensions.
            nt=len(self.weights[0][0]);ns=self.full_rows//nt
            rng=np.random.default_rng(int(weak_row_seed))
            nspace=max(1,weak_rows//nt);space=np.sort(rng.choice(ns,nspace,replace=False))
            # Preserve the spatial zero mode when the spatial basis is Fourier.
            # Replace one selected row so the row budget and sorted order stay fixed.
            if len(axes)>1 and all(boundary.get(a)=='periodic' for a in axes) and 0 not in space:
                space=np.sort(np.concatenate(([0],space[1:])))
            self.row_indices=np.concatenate([space+i*ns for i in range(nt)])
        self.selected_indices=None
        self.observed_zero_weight=None
        self.observed_coverage=None
        self.observed_support_count=None
        self.valid_support_rows=None
        if self.observation_mask is not None:
            # One dimensionless zero-order coverage is shared by every
            # differential order. Derivative-weight sums have physical units
            # and must not be used to normalize derivative columns.
            mask=self.observation_mask.reshape(*self.shape)
            denom=mask;full=mask.new_ones(self.shape)
            observed=(mask>0).to(mask.dtype);support_full=mask.new_ones(self.shape)
            for axis in range(len(self.axes)):
                w=torch.abs(self.weights[axis][0])
                denom=torch.tensordot(w,denom,dims=([1],[axis])).movedim(0,axis)
                full=torch.tensordot(w,full,dims=([1],[axis])).movedim(0,axis)
                support=(w>torch.finfo(w.dtype).eps*w.amax(1,keepdim=True)).to(w.dtype)
                observed=torch.tensordot(support,observed,dims=([1],[axis])).movedim(0,axis)
                support_full=torch.tensordot(support,support_full,dims=([1],[axis])).movedim(0,axis)
            self.observed_zero_weight=denom.reshape(self.full_rows,1)
            self.observed_coverage=self.observed_zero_weight/full.reshape(self.full_rows,1).clamp_min(1e-30)
            self.observed_support_count=observed.reshape(-1)
            min_support=torch.minimum(support_full.reshape(-1),observed.new_tensor(9.0))
            valid=(self.observed_coverage[:,0]>=max(0.25*self.observation_fraction,1e-3)) & (self.observed_support_count>=min_support)
            base=(torch.as_tensor(self.row_indices,device=device,dtype=torch.long)
                  if self.row_indices is not None else torch.arange(self.full_rows,device=device))
            self.selected_indices=base[valid[base]]
            if self.selected_indices.numel()==0:
                raise ValueError('No weak windows contain enough observed points')
        if self.valid_mask is not None:
            # Geometry is separate from observation coverage. Every nonzero
            # quadrature point, at every supported derivative order, must lie
            # inside the physical region. No exterior value is normalized in.
            outside=(~self.valid_mask).reshape(*self.shape).to(torch.float64)
            for axis in range(len(self.axes)):
                support=torch.stack([w != 0 for w in self.weights[axis]]).any(0).to(outside.dtype)
                outside=torch.tensordot(support,outside,dims=([1],[axis])).movedim(0,axis)
            self.valid_support_rows=outside.reshape(-1)==0
            base=(self.selected_indices if self.selected_indices is not None else
                  (torch.as_tensor(self.row_indices,device=device,dtype=torch.long)
                   if self.row_indices is not None else torch.arange(self.full_rows,device=device)))
            self.selected_indices=base[self.valid_support_rows[base]]
            if self.selected_indices.numel()==0:
                raise ValueError('No weak windows lie completely inside valid_mask')
        if self.quality_mask is not None:
            # Reliability filters integration rows; it does not alter the PDE
            # domain, boundary conditions or derivative operator. Check every
            # nonzero quadrature coefficient at every supported derivative order.
            unreliable=(~self.quality_mask).reshape(*self.shape).to(torch.float64)
            for axis in range(len(self.axes)):
                support=torch.stack([w!=0 for w in self.weights[axis]]).any(0).to(unreliable.dtype)
                unreliable=torch.tensordot(support,unreliable,dims=([1],[axis])).movedim(0,axis)
            self.quality_support_rows=unreliable.reshape(-1)==0
            base=(self.selected_indices if self.selected_indices is not None else
                  torch.arange(self.full_rows,device=device))
            retained=base[self.quality_support_rows[base]]
            self.quality_eligible_rows=int(retained.numel())
            if self.quality_eligible_rows==0:
                raise ValueError('No weak windows have complete reliable quality_mask support')
            if weak_rows and len(retained)>weak_rows:
                rng=np.random.default_rng(int(weak_row_seed))
                choice=np.sort(rng.choice(len(retained),int(weak_rows),replace=False))
                retained=retained[torch.as_tensor(choice,device=device,dtype=torch.long)]
            self.selected_indices=retained
            self.quality_selection_audit={'purpose':'measurement_reliability_only',
                'physical_domain_unchanged':True,'full_candidate_rows':self.full_rows,
                'complete_reliable_rows':self.quality_eligible_rows,
                'selected_rows':int(retained.numel()),'weak_row_seed':int(weak_row_seed),
                'reliable_point_fraction':float(self.quality_mask.to(torch.float64).mean()),
                'selection_order':'all_centers_then_full_derivative_support_then_fixed_seed_row_cap'}
        self.rows=(int(self.selected_indices.numel()) if self.selected_indices is not None else
                   (len(self.row_indices) if self.row_indices is not None else self.full_rows))
        self.integral_rows=self.rows
        self.residual_evaluation='integral'
        self.point_indices=None
    def _finite_difference_matrix(self,a,order):
        key=(a,order)
        if key not in self.stencils:
            axis=self.axes.index(a);n=self.shape[axis]
            dx=float(self.coords[a][1]-self.coords[a][0])
            # Higher derivatives retain the minimum number of points required
            # for their order, even when a shorter base width is requested.
            width=min(max(self.finite_difference_width,2*((order+1)//2)+1),n)
            if width<=order:raise ValueError('Too few observations for the requested derivative order')
            mat=np.zeros((n,n))
            for i in range(n):
                inds=np.arange(max(0,min(i-width//2,n-width)),max(0,min(i-width//2,n-width))+width)
                offsets=(inds-i).astype(float);target=np.zeros(width);target[order]=math.factorial(order)
                mat[i,inds]=np.linalg.solve(np.array([offsets**j for j in range(width)]),target)/dx**order
            self.stencils[key]=torch.as_tensor(mat,device=self.device,dtype=torch.float64)
        return self.stencils[key]
    def _quality_window_rows(self,reliable):
        outside=(~reliable).reshape(*self.shape).to(torch.float64)
        for axis in range(len(self.axes)):
            support=torch.stack([w!=0 for w in self.weights[axis]]).any(0).to(outside.dtype)
            outside=torch.tensordot(support,outside,dims=([1],[axis])).movedim(0,axis)
        return outside.reshape(-1)==0
    def _quality_for_derivative_path(self,path):
        if path in self._quality_path_cache:return self._quality_path_cache[path]
        reliable=self.quality_mask.reshape(*self.shape)
        for letters in path:
            for a in sorted(set(letters)):
                axis=self.axes.index(a)
                if self.boundary.get(a)=='periodic':
                    # Fourier differentiation reads the complete periodic line.
                    reliable=reliable.all(axis,keepdim=True).expand(self.shape)
                else:
                    support=(self._finite_difference_matrix(a,letters.count(a))!=0).to(torch.float64)
                    bad=torch.tensordot(support,(~reliable).to(torch.float64),dims=([1],[axis])).movedim(0,axis)
                    reliable=bad==0
        self._quality_path_cache[path]=reliable
        return reliable
    def quality_expression_columns(self,expressions):
        """Reject a column if an internal derivative reads any unreliable point."""
        if self.quality_mask is None:return None
        def paths(expression):
            if not expression.args:return {()}
            children=set().union(*(paths(child) for child in expression.args))
            if is_diff(expression.op) or is_time_diff(expression.op):
                return {path+(expression.op[1:],) for path in children}
            return children
        answer=[]
        selected=(self.selected_indices if self.selected_indices is not None else
                  torch.arange(self.full_rows,device=self.device))
        for expression in expressions:
            dependencies=tuple(sorted(paths(expression)))
            key=str(dependencies)
            if key not in self.quality_derivative_audits:
                reliable=self.quality_mask.reshape(*self.shape)
                for path in dependencies:
                    reliable=reliable & self._quality_for_derivative_path(path)
                available=self._quality_window_rows(reliable)
                selected_safe=int(available[selected].sum())
                accepted=selected_safe==len(selected)
                self.quality_derivative_audits[key]={'internal_derivative_paths':[list(p) for p in dependencies],
                    'complete_reliable_rows_after_internal_derivatives':int(available.sum()),
                    'selected_reliable_rows':selected_safe,'selected_rows':len(selected),
                    'admissible':accepted,
                    'reason':'complete_reliable_derivative_support' if accepted else
                             'internal_derivative_reads_unreliable_measurement',
                    'nonperiodic_difference_stencil_width':self.finite_difference_width,
                    'higher_derivative_minimum_width':'smallest odd width greater than derivative order',
                    'periodic_derivatives_use_complete_line':True}
            answer.append(self.quality_derivative_audits[key]['admissible'])
        return torch.as_tensor(answer,device=self.device,dtype=torch.bool)
    def configure_evaluation(self,metadata):
        """Select integral residuals or split-local observed-point derivatives."""
        width=metadata.get('finite_difference_width',11)
        if isinstance(width,bool) or not isinstance(width,(int,np.integer)) or width<3 or width%2!=1:
            raise ValueError('finite_difference_width must be an odd integer of at least three')
        if int(width)!=self.finite_difference_width:
            self.finite_difference_width=int(width)
            self.stencils.clear();self._quality_path_cache.clear();self.quality_derivative_audits.clear()
        mode=metadata.get('residual_evaluation','integral')
        if mode not in ('integral','pointwise_derivatives'):
            raise ValueError('Unknown residual_evaluation policy: '+str(mode))
        self.residual_evaluation=mode
        if mode=='integral':
            self.rows=self.integral_rows;self.point_indices=None
            return
        if not self.full_observation:
            raise ValueError('pointwise_derivatives requires complete observations; partial observation masks are unsupported')
        if self.valid_mask is not None and not bool(self.valid_mask.all()):
            raise ValueError('pointwise_derivatives requires a complete rectangular geometry; nontrivial valid_mask is unsupported')
        if self.quality_mask is not None and not bool(self.quality_mask.all()):
            raise ValueError('pointwise_derivatives requires complete reliability; use quality-filtered integrals')
        maximum=metadata.get('point_rows',4096)
        if isinstance(maximum,bool) or int(maximum)!=maximum or maximum<0:
            raise ValueError('point_rows must be a nonnegative integer')
        full=int(np.prod(self.shape))
        if maximum and full>maximum:
            rng=np.random.default_rng(int(metadata.get('point_row_seed',0)))
            selected=np.sort(rng.choice(full,int(maximum),replace=False))
            self.point_indices=torch.as_tensor(selected,device=self.device,dtype=torch.long)
        else:self.point_indices=None
        self.rows=full if self.point_indices is None else int(self.point_indices.numel())
    def derivative(self,value,letters):
        value=value.reshape(*self.shape,-1)
        for a in sorted(set(letters)):
            order=letters.count(a);axis=self.axes.index(a);n=self.shape[axis]
            dx=float(self.coords[a][1]-self.coords[a][0])
            if self.boundary.get(a)=='periodic':
                k=2*np.pi*torch.fft.rfftfreq(n,d=dx,device=value.device,dtype=value.dtype)
                factor=(1j*k)**order
                if order%2 and n%2==0:factor[-1]=0
                shape=[1]*value.ndim;shape[axis]=len(k)
                value=torch.fft.irfft(torch.fft.rfft(value,dim=axis)*factor.reshape(shape),n=n,dim=axis)
            else:
                matrix=self._finite_difference_matrix(a,order)
                value=torch.tensordot(matrix,value,dims=([1],[axis])).movedim(0,axis)
        return value.reshape(-1,value.shape[-1])
    def project(self,value,letters='',time_order=0,quality_expressions=None):
        if quality_expressions is not None and self.quality_mask is not None:
            valid=self.quality_expression_columns(quality_expressions)
            projected=self.project(value,letters,time_order=time_order)
            return torch.where(valid.reshape(1,-1),projected,torch.full_like(projected,float('nan')))
        if self.residual_evaluation=='pointwise_derivatives':
            if letters or time_order:value=self.derivative(value,letters+'t'*int(time_order))
            value=value.reshape(int(np.prod(self.shape)),-1)
            return value if self.point_indices is None else value[self.point_indices]
        q=value.reshape(*self.shape,-1)
        if self.quality_mask is not None:
            # Removed values cannot enter selected complete-support rows. This
            # also prevents global centering and NaN*0 from leaking bad values.
            q=torch.where(self.quality_mask.reshape(*self.shape,1),q,
                          torch.zeros((),device=q.device,dtype=q.dtype))
        if self.valid_mask is not None:
            q=torch.where(self.valid_mask.reshape(*self.shape,1),q,
                          torch.zeros((),device=q.device,dtype=q.dtype))
        if self.observation_mask is not None and not self.full_observation:
            mask=self.observation_mask.reshape(*self.shape,1)
            # Hidden NaNs are removed before multiplication. NaN*0 remains NaN.
            q=torch.where(mask>0,q,torch.zeros((),device=q.device,dtype=q.dtype))*mask
            integral=q
            derivative_mask=mask
            mean_numerator=q
            differential=bool(letters or time_order)
            for axis,name in enumerate(self.axes):
                order=time_order if name=='t' else letters.count(name)
                w=self.weights[axis][order]*((-1)**order)
                integral=torch.tensordot(w,integral,dims=([1],[axis])).movedim(0,axis)
                if differential:
                    derivative_mask=torch.tensordot(w,derivative_mask,dims=([1],[axis])).movedim(0,axis)
                    positive=torch.abs(self.weights[axis][0])
                    mean_numerator=torch.tensordot(positive,mean_numerator,dims=([1],[axis])).movedim(0,axis)
            integral=integral.reshape(self.full_rows,-1)
            if differential:
                # Center constants with an observed, positive quadrature mean.
                # This preserves zero response to a constant on a partial mask.
                mean=mean_numerator.reshape(self.full_rows,-1)/self.observed_zero_weight.clamp_min(1e-30)
                integral=integral-mean*derivative_mask.reshape(self.full_rows,1)
            integral=integral/self.observed_coverage.clamp_min(1e-30)
            return integral[self.selected_indices]
        for axis,name in enumerate(self.axes):
            order=time_order if name=='t' else letters.count(name)
            if order:q=q-q.select(axis,0).unsqueeze(axis)
            w=self.weights[axis][order]*((-1)**order)
            q=torch.tensordot(w,q,dims=([1],[axis])).movedim(0,axis)
        q=q.reshape(self.full_rows,-1)
        if self.selected_indices is not None:return q[self.selected_indices]
        return q if self.row_indices is None else q[self.row_indices]

class Evaluator:
    def __init__(self,block):
        self.block=block;self.cache={};self.weak_cache={};self.hits=0;self.computed=0;self.projected=0
        self.parameters=dict(getattr(block,'parameters',{}));self.value_version=0
        self.shared_numeric_cache=True
        self.uncached_batches=0
    def leaf(self,e):
        if e.op.startswith('Param:'):
            name=e.op.split(':',1)[1]
            if name not in self.parameters:raise KeyError('Missing internal parameter '+name)
            return torch.full_like(next(iter(self.block.fields.values())),float(self.parameters[name]))
        value=self.block.fields[e.op]
        if self.block.quality_mask is not None:
            value=torch.where(self.block.quality_mask,value,torch.zeros((),device=value.device,dtype=value.dtype))
        return value
    def update_values(self,fields=None,parameters=None):
        """Replace numeric values while keeping coordinate-only quadrature.

        Every field/parameter update invalidates all value caches, including
        face caches in derived evaluators through dynamic release_values().
        Callers must update through this method rather than mutate fields.
        """
        if fields is not None:
            converted={}
            for name,value in fields.items():
                tensor=torch.as_tensor(value,device=self.block.device,dtype=torch.float64)
                if tensor.numel()!=int(np.prod(self.block.shape)):
                    raise ValueError('Field shape changed; rebuild the observation block')
                converted[name]=tensor.reshape(-1,1)
            self.block.fields=converted
        if parameters is not None:
            self.parameters={str(k):float(v) for k,v in parameters.items()}
            self.block.parameters=dict(self.parameters)
        self.release_values();self.value_version+=1
    def field(self,e):return self.batch([e])
    def _uncached_batch(self,exprs):
        """Evaluate every candidate subtree independently, without stored field values."""
        self.uncached_batches+=1
        def evaluate(expression):
            self.computed+=1
            if not expression.args:return self.leaf(expression)
            values=[evaluate(child) for child in expression.args]
            if expression.op in ('Add','Mul','Div'):
                return {'Add':torch.add,'Mul':torch.mul,'Div':torch.div}[expression.op](*values)
            if is_diff(expression.op) or is_time_diff(expression.op):
                return self.block.derivative(values[0],expression.op[1:])
            return {'Sin':torch.sin,'Cos':torch.cos,'Tanh':torch.tanh,'Exp':torch.exp}[expression.op](values[0])
        if not exprs:
            return torch.empty((int(np.prod(self.block.shape)),0),device=self.block.device,dtype=torch.float64)
        return torch.cat([evaluate(expression) for expression in exprs],1)
    def _uncached_weak(self,exprs=None,compiled_plan=None):
        plan=compiled_plan or self.compile_weak_stream_plan(exprs)
        columns=[]
        for terms in plan['plans']:
            values=[]
            for expression,letters,time_order in terms:
                values.append(self.block.project(self._uncached_batch([expression]),letters,
                    time_order=time_order,quality_expressions=[expression]))
                self.projected+=1
            columns.append(sum(values))
        return torch.cat(columns,1)
    def batch(self,exprs):
        if not self.shared_numeric_cache:return self._uncached_batch(exprs)
        missing=list(dict.fromkeys(e for e in exprs if e not in self.cache));groups={}
        self.hits += len(exprs)-len(missing)
        for e in missing:
            if not e.args:self.cache[e]=self.leaf(e);self.computed+=1
            else:groups.setdefault((e.depth,e.op),[]).append(e)
        for (_,op),members in sorted(groups.items()):
            members=[e for e in members if e not in self.cache]
            if not members:continue
            a=self.batch([e.args[0] for e in members])
            if op in ('Add','Mul','Div'):
                b=self.batch([e.args[1] for e in members]);v={'Add':torch.add,'Mul':torch.mul,'Div':torch.div}[op](a,b)
            elif is_diff(op) or is_time_diff(op):v=self.block.derivative(a,op[1:])
            else:v={'Sin':torch.sin,'Cos':torch.cos,'Tanh':torch.tanh,'Exp':torch.exp}[op](a)
            for j,e in enumerate(members):self.cache[e]=v[:,j:j+1]
            self.computed+=len(members)
        return torch.cat([self.cache[e].to(self.block.device) for e in exprs],1)

    def transient_batch(self, exprs):
        """Evaluate a candidate batch without retaining candidate-sized tensors.

        Search-layer candidates only read the frozen prefix cache.  Keeping every
        transient column in ``self.cache`` creates thousands of Python objects and
        forces the prefix cache to be rebuilt after every batch.  This path keeps
        the same tensor operations while returning the batch as one dense tensor.
        """
        if not self.shared_numeric_cache:return self._uncached_batch(exprs)
        if not exprs:
            return torch.empty((int(np.prod(self.block.shape)), 0),
                               device=self.block.device, dtype=torch.float64)
        if all(e in self.cache for e in exprs):
            self.hits+=len(exprs)
            return torch.cat([self.cache[e].to(self.block.device) for e in exprs], 1)
        signature={(e.depth,e.op) for e in exprs if e not in self.cache}
        if len(signature)==1 and all(e not in self.cache for e in exprs):
            op=exprs[0].op
            if not exprs[0].args:
                self.computed+=len(exprs)
                return torch.cat([self.leaf(e) for e in exprs],1)
            a=self.transient_batch([e.args[0] for e in exprs])
            self.computed+=len(exprs)
            if op in ('Add','Mul','Div'):
                b=self.transient_batch([e.args[1] for e in exprs])
                return {'Add':torch.add,'Mul':torch.mul,'Div':torch.div}[op](a,b)
            if is_diff(op) or is_time_diff(op):return self.block.derivative(a,op[1:])
            return {'Sin':torch.sin,'Cos':torch.cos,'Tanh':torch.tanh,'Exp':torch.exp}[op](a)
        columns=[None]*len(exprs);groups={}
        for i,e in enumerate(exprs):
            if e in self.cache:
                columns[i]=self.cache[e].to(self.block.device);self.hits+=1
            else:groups.setdefault((e.depth,e.op),[]).append((i,e))
        for members in groups.values():
            values=self.transient_batch([e for _,e in members])
            for j,(i,_) in enumerate(members):columns[i]=values[:,j:j+1]
        return torch.cat(columns,1)
    def weak(self,exprs):
        exprs=[canonicalize_linear_derivatives(expression) for expression in exprs]
        if not self.shared_numeric_cache:return self._uncached_weak(exprs)
        def plan(e,letters='',time_order=0):
            while is_diff(e.op) or is_time_diff(e.op):
                if is_time_diff(e.op):time_order+=len(e.op)-1
                else:letters+=e.op[1:]
                e=e.args[0]
            if e.op=='Add':return plan(e.args[0],letters,time_order)+plan(e.args[1],letters,time_order)
            return [(e,''.join(sorted(letters)),time_order)]
        plans=[plan(e) for e in exprs];groups={}
        for e,letters,time_order in dict.fromkeys(k for p in plans for k in p):
            if (e,letters,time_order) not in self.weak_cache:groups.setdefault((letters,time_order),[]).append(e)
        for (letters,time_order),members in groups.items():
            v=self.block.project(self.batch(members),letters,time_order=time_order,quality_expressions=members)
            for j,e in enumerate(members):self.weak_cache[(e,letters,time_order)]=v[:,j:j+1]
            self.projected+=len(members)
        return torch.cat([sum(self.weak_cache[k] for k in p) for p in plans],1)

    @staticmethod
    def compile_weak_stream_plan(exprs):
        """Compile the expression layout once for all block evaluators.

        The plan contains only expression identities and integer gather layouts;
        block values are still computed independently by each evaluator.
        """
        exprs=[canonicalize_linear_derivatives(expression) for expression in exprs]
        def plan(e,letters='',time_order=0):
            while is_diff(e.op) or is_time_diff(e.op):
                if is_time_diff(e.op):time_order+=len(e.op)-1
                else:letters+=e.op[1:]
                e=e.args[0]
            if e.op=='Add':return plan(e.args[0],letters,time_order)+plan(e.args[1],letters,time_order)
            return [(e,''.join(sorted(letters)),time_order)]
        plans=[plan(e) for e in exprs]
        keys=list(dict.fromkeys(k for p in plans for k in p))
        key_index={key:i for i,key in enumerate(keys)}
        groups={}
        for i,key in enumerate(keys):groups.setdefault((key[1],key[2]),[]).append((i,key[0]))
        layouts=[]
        by_length={}
        for i,p in enumerate(plans):by_length.setdefault(len(p),[]).append(i)
        for length,indices in by_length.items():
            gather=torch.as_tensor([[key_index[k] for k in plans[i]] for i in indices],dtype=torch.long)
            layouts.append((length,tuple(indices),gather))
        return {'plans':plans,'keys':keys,'groups':tuple(groups.items()),'layouts':tuple(layouts)}

    def weak_stream(self, exprs=None, compiled_plan=None):
        """Project a transient batch while preserving shared-prefix reuse."""
        if not self.shared_numeric_cache:return self._uncached_weak(exprs,compiled_plan)
        compiled_plan = compiled_plan or self.compile_weak_stream_plan(exprs)
        plans=compiled_plan['plans'];keys=compiled_plan['keys']
        values=[None]*len(keys)
        for i,key in enumerate(keys):
            if key in self.weak_cache:values[i]=self.weak_cache[key].to(self.block.device)
        for (letters,time_order),members in compiled_plan['groups']:
            pending=[(i,e) for i,e in members if values[i] is None]
            if not pending:continue
            projected=self.block.project(self.transient_batch([e for _,e in pending]),letters,
                time_order=time_order,quality_expressions=[e for _,e in pending])
            for j,(i,_) in enumerate(pending):values[i]=projected[:,j:j+1]
            self.projected+=len(pending)
        base=torch.cat(values,1)
        out=torch.empty((base.shape[0],len(plans)),device=base.device,dtype=base.dtype)
        for length,indices,gather in compiled_plan['layouts']:
            gather=gather.to(device=base.device)
            selected=base[:,gather]
            out[:,torch.as_tensor(indices,device=base.device)]=selected.sum(-1) if length>1 else selected[...,0]
        return out
    def weak_direct(self,exprs):
        exprs=[canonicalize_linear_derivatives(expression) for expression in exprs]
        if not self.shared_numeric_cache:return self._uncached_weak(exprs)
        groups={};out=[None]*len(exprs)
        for i,e in enumerate(exprs):
            letters='';time_order=0
            while is_diff(e.op) or is_time_diff(e.op):
                if is_time_diff(e.op):time_order+=len(e.op)-1
                else:letters+=e.op[1:]
                e=e.args[0]
            groups.setdefault((''.join(sorted(letters)),time_order),[]).append((i,e))
        for (letters,time_order),members in groups.items():
            v=self.block.project(self.batch([e for _,e in members]),letters,
                time_order=time_order,quality_expressions=[e for _,e in members])
            for j,(index,_) in enumerate(members):out[index]=v[:,j:j+1]
        return torch.cat(out,1)
    @staticmethod
    def _compact(value):
        storage_bytes=value.untyped_storage().nbytes()
        logical_bytes=value.numel()*value.element_size()
        return value.clone() if storage_bytes>logical_bytes else value
    def retain(self,exprs,compact=True):
        wanted=set()
        def visit(e):
            if e in wanted:return
            wanted.add(e)
            for a in e.args:visit(a)
        for e in exprs:visit(e)
        transform=self._compact if compact else (lambda value:value)
        self.cache={e:transform(v) for e,v in self.cache.items() if e in wanted}
        self.weak_cache={k:transform(v) for k,v in self.weak_cache.items() if k[0] in wanted}
    def offload(self):
        self.cache={e:v.cpu() for e,v in self.cache.items()}
    def prune_to(self,permanent_nodes):
        self.retain(permanent_nodes,compact=False)
    def release_values(self):
        self.cache.clear();self.weak_cache.clear()
