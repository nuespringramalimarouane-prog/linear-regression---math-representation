# Mathematical foundations

## Hypothesis

For one feature, the model predicts `ŷ = wx + b`, where (w) is the slope, (b) is the intercept, and (x) is the input.

## Objective

The implementation minimizes half mean-squared error:

```text
J(w,b) = (1 / 2m) Σᵢ (wx⁽ⁱ⁾ + b - y⁽ⁱ⁾)²
```

The factor (1/2) cancels the two produced when differentiating the square.

## Gradients

Let (e⁽ⁱ⁾ = wx⁽ⁱ⁾ + b - y⁽ⁱ⁾).

```text
∂J/∂w = (1/m) Σᵢ e⁽ⁱ⁾x⁽ⁱ⁾
∂J/∂b = (1/m) Σᵢ e⁽ⁱ⁾
```

Update both parameters in the negative gradient direction: (w ← w - α∂J/∂w), (b ← b - α∂J/∂b).

## Optimizer comparison

| Method | Examples per update | Learning characteristic |
|---|---:|---|
| Loop-based batch | All training examples | Explicit arithmetic, easy to trace |
| Vectorized batch | All training examples | Same mathematics using array operations |
| Mini-batch | A subset | More frequent, noisier updates; shuffles each epoch |

Mini-batch cost history is calculated on the full training set once per epoch. A fixed seed makes batch ordering repeatable.

## Standardization

```text
x_scaled = (x - μ_train) / σ_train
```

The training mean and standard deviation are reused for test observations. This improves numerical conditioning without leaking test-set statistics into training.
