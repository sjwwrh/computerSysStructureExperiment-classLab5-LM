import torch
from cs336_basics import optimizer

def train_test(lr, iteration):
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = optimizer.SGD([weights], lr=lr)
    for t in range(iteration):
        opt.zero_grad()
        loss = (weights**2).mean()
        print(loss.cpu().item())
        loss.backward() 
        opt.step()

def main():
    # print("\nlr = 1e0")
    # train_test(1, 10)

    # print("\nlr = 1e1")
    # train_test(10, 10)

    # print("\nlr = 1e2")
    # train_test(100, 10)

    # print("\nlr = 1e3")
    # train_test(1000, 10)

    print("\nlr = 1e2 iteration = 20")
    train_test(10, 20)

    print("\n")

if __name__ == "__main__":
    main()