import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    true[true == 0] = 1e-8
    mape = np.abs((pred - true) / true)
    arr_2d = mape.squeeze().reshape(-1, 1)

    np.savetxt("data.csv", arr_2d, delimiter=",", fmt="%.6f")
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    true[true == 0] = 1e-8
    return np.mean(np.square((pred - true) / true))


def R2(pred, true):
    ss_total = np.sum((true - np.mean(true)) ** 2)
    ss_residual = np.sum((true - pred) ** 2)
    return 1 - (ss_residual / ss_total)


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    r2 = R2(pred, true)

    return mae, mse, rmse, mape, mspe, r2
