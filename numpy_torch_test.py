import numpy as np
import torch

for i in range(10):
    print(f"\nTest {i + 1}")

    pixels = np.random.rand(1, 28, 28).astype(np.float32)

    tensor = torch.from_numpy(pixels)

    print("Tensor created:", tensor.shape)

    tensor = torch.tensor(pixels)

    print("Copied tensor created:", tensor.shape)

print("\nAll tests completed")