import torch
import torch.nn as nn
import numpy as np
import yaml
from data_loader import Dataset_ETT_hour, Dataset_Pred
from torch.utils.data import DataLoader
from TimeXer_AutoAttention import Model
from tqdm import tqdm
from torch.optim import Adam
from utils import *
from pathlib import Path
from metrics import metric


class TimeSeriesForecast(nn.Module):
    def __init__(self, opt):
        super(TimeSeriesForecast, self).__init__()
        self.opt = opt
        self.device = torch.device('cuda' if opt.use_gpu else 'cpu')
        self.model = self._build_model()
        self.best_loss = None

    def _get_data(self, flag):
        size = [self.opt.seq_len, self.opt.label_len, self.opt.pred_len]
        if flag == 'pred':
            dataset = Dataset_Pred(self.opt.data_path, self.opt.dataset_name, self.opt.seq_len)
            dataloader = DataLoader(dataset, batch_size=1, shuffle=True, drop_last=True)
        elif flag == 'test':
            dataset = Dataset_ETT_hour(self.opt.data_path, self.opt.dataset_name, flag, size, self.opt.features)
            dataloader = DataLoader(dataset, batch_size=1, shuffle=False, drop_last=False)
        else:
            dataset = Dataset_ETT_hour(self.opt.data_path, self.opt.dataset_name, flag, size, self.opt.features)
            dataloader = DataLoader(dataset, batch_size=self.opt.batch_size, shuffle=True, drop_last=True)
        return dataset, dataloader

    def _build_model(self):
        model = Model(self.opt).to(self.device)

        if self.opt.use_multi_gpu and self.opt.use_gpu:
            model = nn.DataParallel(model, device_ids=self.opt.device_ids)
            print("Using multiple GPUs for parallel computing")
        return model

    def _select_optimizer(self):
        model_optim = Adam(self.model.parameters(), lr=self.opt.lr0)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def train(self):
        print('start training')
        train_data, train_loader = self._get_data('train')
        val_data, val_loader = self._get_data('val')
        # test_data, test_loader = self._get_data('test')

        save_dir = str(increment_path(Path(self.opt.project) / self.opt.name, exist_ok=False))
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        with open(save_dir + '/opt.yaml', 'w') as yaml_file:
            yaml.dump(vars(self.opt), yaml_file, default_flow_style=False)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        early_stop_counter = 0
        Train_Loss = []
        Val_Loss = []
        # Test_Loss = []

        if self.opt.use_amp:
            scaler = torch.amp.GradScaler()

        for epoch in range(self.opt.epoch):
            print('Epoch: {} '.format(epoch))
            iter_count = 0
            train_loss = []
            train_steps = len(train_loader)
            self.model.train()
            pbar = tqdm(total=train_steps)
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.opt.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.opt.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.opt.use_amp:
                    with torch.amp.autocast(device_type='cuda'):
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        f_dim = -1 if self.opt.features == 'MS' else 0
                        outputs = outputs[:, -self.opt.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.opt.pred_len:, f_dim:].to(self.device)

                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())

                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()

                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    f_dim = -1 if self.opt.features == 'MS' else 0
                    outputs = outputs[:, -self.opt.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.opt.pred_len:, f_dim:].to(self.device)

                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                    loss.backward()
                    model_optim.step()

                pbar.update(1)

            train_loss = np.average(train_loss)
            val_loss = self.val(val_loader, criterion)
            # test_loss = self.val(test_loader, criterion)

            Train_Loss.append(train_loss)
            Val_Loss.append(val_loss)



            print("Train Loss: {:.4e} | Val Loss: {:.4e}".format(train_loss, val_loss))
            pbar.close()

            if self.best_loss is None or self.best_loss > val_loss:
                self.best_loss = val_loss
                print(f'saving model ...')
                save_path = os.path.join(save_dir, 'best.pth')
                torch.save(self.model.state_dict(), save_path)
                early_stop_counter = 0
            else:
                early_stop_counter += 1
                if self.opt.early_stop and early_stop_counter > self.opt.patience:
                    save_path = os.path.join(save_dir, 'final.pth')
                    torch.save(self.model.state_dict(), save_path)
                    print("Early stopping")
                    break

            if epoch == self.opt.epoch - 1:
                save_path = os.path.join(save_dir, 'final.pth')
                torch.save(self.model.state_dict(), save_path)


            adjust_learning_rate(model_optim, epoch+1, self.opt)


        loss_pic(Train_Loss, Val_Loss, name=os.path.join(save_dir, 'loss.pdf'))
        print("files are saved in {}".format(save_dir))

    def val(self, val_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(val_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.opt.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.opt.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.opt.use_amp:
                    with torch.amp.autocast(device_type='cuda'):
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.opt.features == 'MS' else 0
                outputs = outputs[:, -self.opt.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.opt.pred_len:, f_dim:].to(self.device)
                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
            total_loss = np.average(total_loss)
            self.model.train()
            return total_loss

    def test(self, model_path):
        test_data, test_loader = self._get_data(flag='test')
        print('loading model ...')
        self.model.load_state_dict(torch.load(model_path, weights_only=False))

        preds = []
        trues = []
        save_dir = str(increment_path(Path(self.opt.project) / self.opt.name, exist_ok=False))
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        with open(save_dir + '/opt.yaml', 'w') as yaml_file:
            yaml.dump(vars(self.opt), yaml_file, default_flow_style=False)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.opt.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.opt.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.opt.use_amp:
                    with torch.amp.autocast(device_type='cuda'):
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.opt.features == 'MS' or self.opt.features == 'M' else 0
                outputs = outputs[:, -self.opt.pred_len:, :]
                batch_y = batch_y[:, -self.opt.pred_len:, :].to(self.device)

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                shape = outputs.shape
                outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)

                if i % 50 == 0:
                    input = batch_x.detach().cpu().numpy()
                    shape = input.shape
                    input = test_data.inverse_transform(input.squeeze(0)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(save_dir, str(i) + '.pdf'))

        preds = np.array(preds)
        trues = np.array(trues)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])


        mae, mse, rmse, mape, mspe, r2 = metric(preds, trues)
        print('mse:{}, mae:{}, rmse:{}, r2:{}'.format(mse, mae, rmse, r2))
        f = open(save_dir + "/result_long_term_forecast.txt", 'a')
        f.write('mse:{}, mae:{}, r2:{}'.format(mse, mae, r2))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(save_dir + '/metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(save_dir + '/pred.npy', preds)
        np.save(save_dir + '/true.npy', trues)
        print("files are saved in {}".format(save_dir))


