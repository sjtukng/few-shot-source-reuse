"""Read the released XRV legacy archives with PyTorch's restricted loader."""

import io
import pickletools
import sys

import torch
from torchvision.models.densenet import DenseNet, _DenseBlock, _DenseLayer, _Transition

import specialist_models


CLASSES = (DenseNet, _DenseBlock, _DenseLayer, _Transition)
CLASS_GLOBALS = {'torchxrayvision.models '+cls.__name__ for cls in CLASSES}
MEMO_IN = {'BINPUT', 'LONG_BINPUT'}
MEMO_OUT = {'BINGET', 'LONG_BINGET'}


def restore_xrv_module(tag, cls, file_name, source_text):
    if tag != 'module' or cls not in CLASSES or type(file_name) is not str or type(source_text) is not str:
        raise ValueError('Unexpected XRV legacy module reference')
    return cls


def repair_module_references(checkpoint):
    raw = checkpoint.read_bytes()
    stream = io.BytesIO(raw)
    for _ in range(3):
        list(pickletools.genops(stream))
    ops = [(op.name, arg, pos) for op,arg,pos in pickletools.genops(stream)]
    required = {'collections OrderedDict', 'torch FloatStorage', 'torch LongStorage',
                'torch._utils _rebuild_parameter', 'torch._utils _rebuild_tensor_v2',
                'torch.nn.modules.activation ReLU', 'torch.nn.modules.batchnorm BatchNorm2d',
                'torch.nn.modules.container Sequential', 'torch.nn.modules.conv Conv2d',
                'torch.nn.modules.linear Linear', 'torch.nn.modules.pooling AvgPool2d',
                'torch.nn.modules.pooling MaxPool2d'} | CLASS_GLOBALS
    if {arg for op,arg,_ in ops if op == 'GLOBAL'} != required:
        raise ValueError('Unexpected globals in legacy XRV weights')

    resolver = f'c{restore_xrv_module.__module__}\n{restore_xrv_module.__name__}\n'.encode('ascii')
    patches, found, tuple_ids = {}, set(), set()
    for i,(op,arg,_) in enumerate(ops):
        if op != 'GLOBAL' or arg not in CLASS_GLOBALS:
            continue
        first = i-1
        while ops[first][0] != 'MARK':
            first -= 1
        last = i+1
        while ops[last][0] not in ('BINPERSID', 'STOP'):
            last += 1
        fields = [(name, value) for name,value,_ in ops[first:last] if name not in MEMO_IN]
        if (ops[last][0] != 'BINPERSID' or ops[last-1][0] not in MEMO_IN or len(fields) != 6
                or fields[2] != ('GLOBAL',arg) or fields[-1][0] != 'TUPLE'
                or fields[1][0] not in {'BINUNICODE'} | MEMO_OUT
                or fields[3][0] not in {'BINUNICODE'} | MEMO_OUT or fields[4][0] != 'BINUNICODE'):
            raise ValueError('Unexpected layout of XRV legacy module tuple')
        patches[ops[first][2]] = (0,resolver)
        patches[ops[last][2]] = (1,b'R')  # Call only the locally allowlisted resolver.
        tuple_ids.add(ops[last-1][1])
        found.add(arg)
    if found != CLASS_GLOBALS or len(tuple_ids) != len(CLASSES):
        raise ValueError('Incomplete legacy XRV module references')
    if any(op in MEMO_OUT and arg in tuple_ids for op,arg,_ in ops):
        raise ValueError('Unexpected reuse of an XRV legacy module tuple')

    fixed = io.BytesIO()
    start = 0
    for pos,(skip, contents) in sorted(patches.items()):
        fixed.write(raw[start:pos])
        fixed.write(contents)
        start = pos+skip
    fixed.write(raw[start:])
    fixed.seek(0)
    return fixed


original_loader = specialist_models.load_xrv


def load_xrv_legacy(checkpoint):
    with torch.serialization.safe_globals([restore_xrv_module]):
        return original_loader(repair_module_references(checkpoint))


if __name__ == '__main__':
    from encode_specialist import main

    specialist_models.load_xrv = load_xrv_legacy
    main(*sys.argv[1:])
