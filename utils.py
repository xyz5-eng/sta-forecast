from pathlib import Path
import os
import matplotlib.pyplot as plt


def increment_path(path, exist_ok=False, sep='', mkdir=False):
    path = Path(path)  # os-agnostic
    if path.exists() and not exist_ok:
        path, suffix = (path.with_suffix(''), path.suffix) if path.is_file() else (path, '')

        # Method 1
        for n in range(2, 9999):
            p = f'{path}{sep}{n}{suffix}'  # increment path
            if not os.path.exists(p):  #
                break
        path = Path(p)

    if mkdir:
        path.mkdir(parents=True, exist_ok=True)  # make directory

    return path


def visual(true, preds=None, name='./pic/test.pdf'):
    """
    Results visualization
    """
    plt.figure()
    if true is not None:
        plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')
    plt.close()


def loss_pic(train_loss=None, val_loss=None, test_loss=None, name=''):
    plt.figure()
    if train_loss is not None:
        plt.plot(train_loss, label='train loss', linewidth=2)
    if val_loss is not None:
        plt.plot(val_loss, label='val loss', linewidth=2)
    if test_loss is not None:
        plt.plot(test_loss, label='test loss', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')
    plt.close()


def adjust_learning_rate(optimizer, epoch, opt):
    lr = opt.lr0 * (opt.lrf ** ((epoch - 1) // 1))
    # frac = (epoch - 1) / (opt.epoch - 1)  # 从 0 到 1
    # lr_start = opt.lr0
    # lr_end = opt.lr0 * opt.lrf
    # 线性插值
    # lr = lr_start * (1 - frac) + lr_end * frac
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    print('Updating learning rate to {}'.format(lr))
