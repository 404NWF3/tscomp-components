"""Human-reviewed crosswalk from each final submodule to the reference forecast.

One row per sub_NN file, in source order. The first field addresses a *native*
plate by slot and site (two sites for shared embedding modules). Only the listed
native blocks, native annotation indices and printed regions are highlighted.
A dash means no separate position in the paper / no matching computation.
"""
from validate import SLOTS

POSITIONS = {
    'dlinear': [
        '2A proj 1,2 -', '1A trend,season 1,2,3 -', '3A s,t 1 -',
        '3A s,t 2,3,4 -', '4A s,t,add 1,2 -', '5A add,out 1,2 -'],
    'patchtst': [
        '1A proj 1 -', '1A norm 2,3,4 n', '2A patch 1 -',
        '2A patch 2,3 p,e', '2A patch 4 p', '2A pos 4 e',
        '3A enc 1,2,3,4,5 a', '4A enc,unfold 1,2 -',
        '5A head 2,3 h', '5A inv 5 -'],
    'autoformer': [
        '1A avg 3,4 init', '1A trend,season 1,2,5,6 init',
        '2AB ee,de 2 -', '2AB ee,de 1,3,5 -',
        '3A enc 1,2,3 ac', '3A eres 4,5,6,7,8,9 ed1,ef,ed2',
        '3A memory 10 -', '4A dec 3 self', '4A dec 5,6 cross',
        '4A dres,acc 4,7,8,9,10 dd1,dd2,df,dd3,trend',
        '4A acc 10 trend', '4A proj 11 -', '5A sum,out 1,3 pred'],
    'timesnet': [
        '1A norm 1,2,3 -', '2A emb 1 -', '2A emb 1 -', '2A emb 1 -',
        '2A emb 1,2 -', '2A expand 3,4 -', '3A block,block2 1,2,3 fft',
        '3A block,block2 4 reshape', '3A block,block2 5,6 inc,flat',
        '3A block,block2 6 weight,sum', '3A ln1,ln 7 res',
        '4A ln,head 1 -', '5A head 1 -', '5A inv,out 2,3,4 -'],
    'timemixer': [
        '1A pool,marks 1,2,3 down', '1A norm 4 -', '1A fold 5 -',
        '1A fold - -', '2A emb 2 -', '2A emb 3,4 -', '3A pdm 1 dec',
        '3A pdm - -', '3A pdm 2,4 s', '3A pdm 3,4 t', '3A pdm 5,6 ff',
        '5A predict,proj 1,2,3 p', '5A predict - -', '5A sum 4 sum',
        '1B denorm 1,2,3 -'],
    'itransformer': [
        '1A norm 1,2,3,4 -', '2A invert 1 emb', '2A invert 2 emb', '2A proj 3 emb',
        '3A enc 1 att', '3A enc 2,3 att', '3A enc 3,4,5,6 norm,ff,norm2',
        '3A ln 7 -', '4A ln,head 1,2 -', '5A head,cut 1,2,3 y', '5A inv 4 -'],
    'nonstationary_transformer': [
        '1A stats,norm 2,3 stat,norm', '1A raw,factors 4,5,6 project',
        '2AB ee,de 2 emb', '2AB ee,de 3 emb', '2AB ee,de 4 emb', '2AB ee,de 3,4,5 emb',
        '3A enc 1,2,3,4 enc', '3A enc 5,6 enc', '3A enc 7 enc',
        '1A init 7 -', '4A self 2,3 dec', '4A cross 4,5 dec', '4A proj 5,6 dec',
        '4A proj 6 dec', '4A proj 7 dec', '5A restore 2 denorm'],
    'informer': [
        '1A x,ee,xd,de 1,2 -', '2A ee 2 -', '2A ee 4 -', '2A ee 3 -', '2A ee 3,4,5 -',
        '2B de 2 -', '2B de 4 -', '2B de 3 -', '2B de 3,4,5 -',
        '3A att1,att2 1,2,3,4,7 a', '3A distil 5,6 ds', '3A att2,memory - -',
        '3A memory 8 -', '4A causal 2,3,4 m', '4A cross 5,6 d',
        '4A proj 7 d', '4A proj,out 8 y'],
    'fedformer': [
        '1A avg,trend,season 1,2,3,4,5 init', '2AB ee,de 2 -', '2AB ee,de 3,4,5 -',
        '3A enc,eres,memory 1,2,3,4,5,6,7,8,9,10,11,12 feb,ed1,ef,ed',
        '4A dec 3 db', '4A dec 5,6 att',
        '4A dres,acc 4,7,8,9,10,11 d1,d2,ff,d,t', '4A proj 11 -', '5A sum,out 1,3 y'],
    'crossformer': [
        '1A axis,pad 1,2,3 -', '2A patch 1,2,3 dsw', '2A e0 4,5,6,7 dsw',
        '3A merge 6 s', '3A e1,e2 1,2 tsa', '3A e1,e2 3,4,5 tsa',
        '4A query 0 q', '4A d0,d1,d2 1 d1,d2,d3',
        '4A d0,d1,d2 2,3,4 d1,d2,d3', '4A d0,d1,d2 5 d1,d2,d3',
        '4A sum,layout 6,7 sum', '5A out 2 -']
}

NOTES = {
    ('patchtst',8):'原版在恢复通道前标出交接位置。拆解版先由装配器恢复通道，再将四维张量交给透传组件。',
    ('patchtst',9):'恢复通道和预测后换轴由装配器完成，预测头只负责展平、投影与 Dropout。',
    ('dlinear',3):'原版先换轴，拆解版将每个变量取出并组成元组。两侧标的是进入线性层前的对应位置。',
    ('nonstationary_transformer',16):'原版先还原全长序列再裁剪。拆解版由装配器先裁剪，子组件只还原预测段。',
    ('nonstationary_transformer',2):'原版在指数运算前限制上界。拆解版直接计算指数。一次回装通过不代表极端输入下都一致。',
    ('timesnet',14):'原版先反标准化再裁剪。拆解版先取预测段，再用保存的统计量恢复尺度。',
    ('fedformer',2):'同一卷积类在编码端与解码端分别实例化。解码端由装配器直接访问，权重分开。',
    ('fedformer',7):'原版局部图将末端归一化与投影合写为一步，拆解版只在这里做前者。',
    ('fedformer',8):'原版局部图将末端归一化与投影合写为一步，拆解版在这里做线性投影。',
    ('informer',1):'原版局部图展开编码入口。拆解版在编码与解码入口都调用此透传组件。',
    ('itransformer',11):'此文件还原尺度，装配器负责裁剪预测段。',
    ('timemixer',4):'通道独立时只传递原值。原版图标出分支入口，移动平均仅用于通道混合配置。',
    ('timemixer',7):'分解方法由配置二选一。当前原版图展示移动平均路径。',
    ('timemixer',8):'通道独立时跳过跨通道混合。原版图标出可选操作所在的 PDM。',
    ('timemixer',13):'通道独立时跳过趋势支路重构。原版图标出相应预测位置。',
    ('informer',12):'显式透传。原版图仅标出编码器末端的交接位置。',
    ('fedformer',4):'规划名称为 FourierEncoderStack。最终装配调用该文件中的 Encoder。',
    ('informer',17):'原版在解码器末端投影，在模型入口裁剪。拆解版在此文件中完成投影和裁剪，归一化由装配器单独执行。',
    ('patchtst',6):'此处学习的是片段位置，不读取日历时间戳。',
    ('crossformer',3):'预测使用片段位置编码，不读取日历时间戳。'
}

def locate(key,number):
    address, nodes, steps, regions=POSITIONS[key][number-1].split()
    return dict(slot=SLOTS[int(address[0])-1],sites=list(address[1:]),
                nodes=nodes.split(','), steps=[] if steps=='-' else list(map(int,steps.split(','))),
                regions=[] if regions=='-' else regions.split(','), note=NOTES.get((key,number),''))
