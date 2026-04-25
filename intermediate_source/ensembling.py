# -*- coding: utf-8 -*-
"""
모델 앙상블 (Model ensembling)
================

이 튜토리얼에서는 ``torch.vmap`` 을 사용하여 모델 앙상블을 벡터화(vectorize)하는 방법을 설명합니다.

모델 앙상블(model ensembling)이란
-------------------------
모델 앙상블(model ensembling)은 여러 모델의 예측을 함께 결합하는 것입니다. 
전통적으로는 각 모델을 별도의 입력에서 실행한 다음 예측을 결합하여 수행됩니다. 
하지만, 동일한 구조의 모델을 실행하는 경우, ``torch.vmap`` 을 사용하여 함께 결합할 수 있습니다. 
``vmap`` 은 입력 텐서의 차원에 걸쳐 함수를 매핑하는 함수 변환입니다. 
그 용도 중 하나는 for 루프를 제거하고 벡터화를 통해 속도를 높이는 것입니다.

간단한 MLP 모델을 사용하여 모델 앙상블을 벡터화하는 방법을 보여드리겠습니다. 

.. note::

   이 튜토리얼은 PyTorch 2.0.0 이상이 필요합니다. 
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(0)

# 아래는 간단한 MLP 모델입니다. 
class SimpleMLP(nn.Module):
    def __init__(self):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.flatten(1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.fc3(x)
        return x

######################################################################
# MNIST 데이터셋을 사용한다고 가정하여 더미 이미지(dummy image)를 생성해봅시다. 
# 더미 이미지는 28x28 크기이며, 미니배치(minibatch)의 크기는 64입니다. 
# 또한, 10개의 서로 다른 모델의 예측을 결합한다고 가정해봅시다.

device = 'cuda'
num_models = 10

data = torch.randn(100, 64, 1, 28, 28, device=device)
targets = torch.randint(10, (6400,), device=device)

models = [SimpleMLP().to(device) for _ in range(num_models)]

######################################################################
# 예측을 생성하는 두 가지 옵션이 있습니다. 
# 각 모델에 다른 무작위 미니배치를 제공할 수 있습니다. 
# 또는, 각 모델에 동일한 미니배치를 실행할 수도 있습니다. 
# (예: 서로 다른 모델 초기화의 효과를 테스트하는 경우)

######################################################################
# 첫 번째 옵션: 각 모델에 다른 무작위 미니배치를 제공하는 것입니다.

minibatches = data[:num_models]
predictions_diff_minibatch_loop = [model(minibatch) for model, minibatch in zip(models, minibatches)]

######################################################################
# 두 번째 옵션: 각 모델에 동일한 미니배치를 제공하는 것입니다.

minibatch = data[0]
predictions2 = [model(minibatch) for model in models]

######################################################################
# ``vmap`` 을 사용하여 앙상블을 벡터화하기
# ----------------------------------------
#
# ``vmap`` 을 사용하여 for 루프를 가속화(speed up)해봅시다. 
# ``vmap`` 을 사용하기 위해 먼저 모델을 준비해야 합니다.

# 먼저, 모델의 상태를 함께 결합하기 위해 각 매개변수(parameter)를 스태킹(stack)해야 합니다. 
# 예를 들어, ``model[i].fc1.weight`` 의 shape은 ``[784, 128]``입니다. 
# 우리는 각 모델의 ``.fc1.weight`` 를 스태킹하여 큰 가중치(weight)를 만들어 낼 것입니다. 
# 이 큰 가중치의 shape은 ``[10, 784, 128]`` 이 될 것입니다. 
# PyTorch는 이 작업을 수행하기 위한 편리한 함수인 ``torch.func.stack_module_state`` 를 제공합니다.

from torch.func import stack_module_state

params, buffers = stack_module_state(models)

######################################################################
# 다음으로, ``vmap`` 을 적용할 함수를 정의해야 합니다. 
# 이 함수는 매개변수와 버퍼, 입력을 받아서 해당 매개변수, 버퍼, 입력을 사용하여 모델을 실행해야 합니다. 
# 이를 위해 ``torch.func.functional_call`` 을 사용할 것입니다.

from torch.func import functional_call
import copy

# 모델 중 하나의 "무상태(stateless)" 버전을 구성합니다. 
# 매개변수가 메타 텐서(meta Tensors)이고 저장소(storage)가 없기 때문에 "무상태"입니다.
base_model = copy.deepcopy(models[0])
base_model = base_model.to('meta')

def fmodel(params, buffers, x):
    return functional_call(base_model, (params, buffers), (x,))

######################################################################
# 
# 기본적으로, ``vmap`` 은 전달된 함수에 대한 모든 입력의 첫 번째 차원에 걸쳐 함수를 매핑합니다.
# ``stack_module_state`` 를 사용한 후, 각 ``params`` 와 버퍼는 앞에 'num_models' 크기의 추가 차원이 있으며, 미니배치도 'num_models' 크기의 차원이 있습니다.

print([p.size(0) for p in params.values()]) # show the leading 'num_models' dimension

assert minibatches.shape == (num_models, 64, 1, 28, 28) # verify minibatch has leading dimension of size 'num_models'

from torch import vmap

predictions1_vmap = vmap(fmodel)(params, buffers, minibatches)

# verify the ``vmap`` predictions match the
assert torch.allclose(predictions1_vmap, torch.stack(predictions_diff_minibatch_loop), atol=1e-3, rtol=1e-5)

######################################################################
# 두 번째 옵션: 동일한 미니배치를 사용하여 예측을 얻는 것입니다.

# ``vmap`` 에는 매핑할 차원을 지정하는 ``in_dims`` 인자가 있습니다.
# ``None`` 을 사용하여 모든 10개 모델에 동일한 미니배치를 적용한다고 ``vmap`` 에 알려줍니다.

predictions2_vmap = vmap(fmodel, in_dims=(0, 0, None))(params, buffers, minibatch)

assert torch.allclose(predictions2_vmap, torch.stack(predictions2), atol=1e-3, rtol=1e-5)

######################################################################
# 참고: ``vmap`` 이 변환할 수 있는 함수 유형에는 제한이 있습니다. 
# 가장 잘 변환되는 함수는 순수 함수(pure functions)입니다. 
# 순수 함수란 출력이 입력에 의해서만 결정되고 부작용(side effect)이 없는 함수입니다. (예: mutation)
# ``vmap`` 은 임의의 Python 데이터 구조의 mutation을 처리할 수 없지만, 많은 제자리(in-place) PyTorch 연산을 처리할 수 있습니다. 

######################################################################
# 성능
# -----------
# 아래를 통해 성능 수치를 확인해보세요.

from torch.utils.benchmark import Timer
without_vmap = Timer(
    stmt="[model(minibatch) for model, minibatch in zip(models, minibatches)]",
    globals=globals())
with_vmap = Timer(
    stmt="vmap(fmodel)(params, buffers, minibatches)",
    globals=globals())
print(f'Predictions without vmap {without_vmap.timeit(100)}')
print(f'Predictions with vmap {with_vmap.timeit(100)}')

######################################################################
# ``vmap`` 을 사용함으로써 큰 속도 향상이 있습니다. 
# 일반적으로, ``vmap`` 을 사용한 벡터화는 for 루프에서 함수를 실행하는 것보다 빠르고 수동 배치와 견줄만한 성능을 제공합니다. 
# 그러나, 특정 연산에 대한 ``vmap`` 규칙을 구현하지 않았거나 기본 커널이 이전 하드웨어(GPU)에 최적화되지 않은 경우와 같은 몇 가지 예외가 있습니다. 
# 이러한 경우가 발생하면 GitHub에서 이슈를 열어 알려주세요. 