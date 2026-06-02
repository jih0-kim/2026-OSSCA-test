# -*- coding: utf-8 -*-
"""
PyTorch: Tensors
----------------

제곱 유클리드 거리를 최소화함으로써 :math:`-\pi`부터 :math:`pi`까지의 구간에서
:math:`y=\sin(x)`을 예측하도록 3차 다항식을 학습합니다.

이 구현은 PyTorch Tensor를 사용하여 순전파, 손실, 역전파를 직접 계산합니다.

PyTorch Tensor는 기본적으로 NumPy 배열과 유사하게 딥러닝, 연산 그래프, 
또는 변화도에 대한 정보를 스스로 가지고 있지 않으며, 임의의 수치 연산을 위해 사용되는
일반적인 n-차원 배열입니다.

PyTorch 텐서는 CPU 및 GPU에서도 연산을 수행할 수 있다는 점에서 NumPy 배열과 다릅니다.
GPU에서 연산을 수행하려면 텐서를 CUDA 데이터 타입으로 변환하기만 하면 됩니다.
"""

import torch
import math


dtype = torch.float
device = torch.device("cpu")
# device = torch.device("cuda:0") # Uncomment this to run on GPU

# Create random input and output data
x = torch.linspace(-math.pi, math.pi, 2000, device=device, dtype=dtype)
y = torch.sin(x)

# Randomly initialize weights
a = torch.randn((), device=device, dtype=dtype)
b = torch.randn((), device=device, dtype=dtype)
c = torch.randn((), device=device, dtype=dtype)
d = torch.randn((), device=device, dtype=dtype)

learning_rate = 1e-6
for t in range(2000):
    # Forward pass: compute predicted y
    y_pred = a + b * x + c * x ** 2 + d * x ** 3

    # Compute and print loss
    loss = (y_pred - y).pow(2).sum().item()
    if t % 100 == 99:
        print(t, loss)

    # Backprop to compute gradients of a, b, c, d with respect to loss
    grad_y_pred = 2.0 * (y_pred - y)
    grad_a = grad_y_pred.sum()
    grad_b = (grad_y_pred * x).sum()
    grad_c = (grad_y_pred * x ** 2).sum()
    grad_d = (grad_y_pred * x ** 3).sum()

    # Update weights using gradient descent
    a -= learning_rate * grad_a
    b -= learning_rate * grad_b
    c -= learning_rate * grad_c
    d -= learning_rate * grad_d


print(f'Result: y = {a.item()} + {b.item()} x + {c.item()} x^2 + {d.item()} x^3')
