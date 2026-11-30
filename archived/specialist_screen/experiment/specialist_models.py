import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import densenet121
from torchvision.models.densenet import DenseNet, _DenseBlock, _DenseLayer, _Transition


def xrv_transform(image):
    image = image.convert('L')
    width, height = image.size
    side = min(width,height)
    left, top = (width-side)//2,(height-side)//2
    image = image.crop((left,top,left+side,top+side)).resize((224,224),Image.Resampling.BILINEAR)
    pixels = np.asarray(image,dtype=np.float32)*(2048.0/255.0)-1024.0
    return torch.from_numpy(pixels[None])


def load_xrv(checkpoint):
    inspected_layers = [nn.Module,nn.Sequential,nn.ModuleList,nn.ModuleDict,nn.Conv2d,nn.BatchNorm2d,nn.ReLU,
                        nn.MaxPool2d,nn.AvgPool2d,nn.AdaptiveAvgPool2d,nn.Linear,nn.Dropout,
                        DenseNet,_DenseBlock,_DenseLayer,_Transition]
    aliases = [(layer,module+'.'+layer.__name__)
               for module in ('torchxrayvision.models','xrv.models','densenet')
               for layer in (DenseNet,_DenseBlock,_DenseLayer,_Transition)]
    with torch.serialization.safe_globals(inspected_layers+aliases):
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
    state = saved.state_dict() if isinstance(saved,nn.Module) else saved.get('state_dict',saved)
    prefix = 'features.'
    visual = {re.sub(r'\.(norm|relu|conv)\.([12])\.',r'.\1\2.',key[len(prefix):]): value
              for key,value in state.items() if key.startswith(prefix)}
    model = densenet121(weights=None)
    model.features.conv0 = nn.Conv2d(1,64,7,stride=2,padding=3,bias=False)
    model.features.load_state_dict(visual,strict=True)
    image_encoder = nn.Sequential(model.features,nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(1)).eval().cuda()
    print('Strictly loaded DenseNet121 visual parameters:',len(visual),flush=True)
    return image_encoder,xrv_transform


def load_biovil(checkpoint):
    sys.path.insert(0,str(Path('vendor').resolve()))
    from health_multimodal.image.data.transforms import create_chest_xray_transform_for_inference
    from health_multimodal.image.model.model import ImageModel
    from health_multimodal.image.model.types import ImageEncoderType
    from health_multimodal.image.utils import TRANSFORM_RESIZE

    model = ImageModel(img_encoder_type=ImageEncoderType.RESNET50_MULTI_IMAGE,joint_feature_size=128,
                       freeze_encoder=True)
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    model = model.eval().cuda()
    transform = create_chest_xray_transform_for_inference(resize=TRANSFORM_RESIZE,center_crop_size=448)
    print('Strictly loaded BioViL-T visual parameters:',len(state),'resize',TRANSFORM_RESIZE,'crop',448,flush=True)
    return lambda batch: model(batch).projected_global_embedding,lambda image: transform(image.convert('L'))


def make_encoder(tag, checkpoint):
    if tag in ('mimic','padchest'):
        return load_xrv(checkpoint)
    return load_biovil(checkpoint)
