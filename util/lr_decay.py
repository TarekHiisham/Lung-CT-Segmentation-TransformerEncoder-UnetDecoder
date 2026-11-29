"""Layer-wise learning-rate decay grouping for transformer encoder blocks."""
def get_layer_id(name, num_layers):
    if name.startswith(('stem','down1','down2','down3','transformer.patch_embed')): return 0
    if name.startswith('transformer.blocks.'):
        return int(name.split('.')[2])+1
    if name.startswith('transformer.norm'): return num_layers
    return num_layers+1

def param_groups_lrd(model, weight_decay=1e-4, layer_decay=0.85):
    depth=len(model.transformer.blocks)
    groups={}
    for name,param in model.named_parameters():
        if not param.requires_grad: continue
        layer=get_layer_id(name,depth)
        no_decay=(param.ndim==1 or name.endswith('bias') or 'pos_embed' in name)
        key=(layer, no_decay)
        if key not in groups:
            groups[key]={'params':[],'weight_decay':0.0 if no_decay else weight_decay,
                         'lr_scale':layer_decay**(depth+1-layer)}
        groups[key]['params'].append(param)
    return list(groups.values())
