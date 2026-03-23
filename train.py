import argparse
import torch
from forcast import TimeSeriesForecast


def main():
    parser = argparse.ArgumentParser()
    # input parameter
    parser.add_argument('--data_path', type=str, default='dataset/ssa_lyg.csv')
    parser.add_argument('--dataset_name', type=str, default='train')
    parser.add_argument('--seq_len', type=int, default=168, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=0, help='start token length')
    parser.add_argument('--pred_len', type=int, default=168, help='prediction sequence length')

    # model parameter
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--use_norm', type=int, default=True, help='use norm and denorm')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--patch_len', type=int, default=24, help='patch length for TimeXer')
    parser.add_argument('--features', type=str, default='MS',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')

    # training parameters
    parser.add_argument('--epoch', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr0', type=float, default=0.0001, help='initial optimizer learning rate')
    parser.add_argument('--lrf', type=float, default=0.95, help='scaling factor of optimizer learning rate')
    parser.add_argument('--use_amp', type=bool, default=False, help='use automatic mixed precision training')
    parser.add_argument('--early_stop', type=bool, default=True, help='early stopping')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    parser.add_argument('--project', default='runs/train', help='save to project/name')
    parser.add_argument('--name', default='exp', help='save to project/name')

    # equipment parameters
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--use_multi_gpu', type=bool, default=False, help='use multiple gpus')


    opt = parser.parse_args()
    opt.use_gpu = True if torch.cuda.is_available() and opt.use_gpu else False
    num_gpus = torch.cuda.device_count()
    print(f"number of GPUs: {num_gpus}")

    if opt.use_gpu and opt.use_multi_gpu and num_gpus > 1:
        opt.device_ids = list(range(num_gpus))

    EXP = TimeSeriesForecast
    exp = EXP(opt)

    exp.train()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
