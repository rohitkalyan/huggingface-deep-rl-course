from train import train
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--target', type=int, default=1500000)
    train(target=p.parse_args().target, resume=True)
