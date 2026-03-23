from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
import pandas as pd
from timefeatures import time_features


class TimeSeriesDataset(Dataset):
    def __init__(self, xlsx_file, dataset_name, flag, size):
        """
        :param xlsx_file: HDF5 file path
        :param dataset_name: Dataset name storing time series data in the HDF5 file
        :param flag: 'train', 'val', 'test'
        :param size: [seq_len, label_len, pred_len]
        """
        self.xlsx_file = xlsx_file
        self.dataset_name = dataset_name
        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]
        self.scaler = StandardScaler()

        # Open xlsx file
        df = pd.read_excel(self.xlsx_file, header=1)
        df = df.iloc[:, 1:]
        data = df.to_numpy()

        # Split into training set, test set, and validation set
        assert flag in ['train', 'test', 'val']
        train_size = int(0.7 * data.shape[0])
        test_size = int(0.2 * data.shape[0])
        val_size = data.shape[0] - train_size - test_size

        # assert flag in ['train', 'val']
        # train_size = int(0.8 * data.shape[0])
        # val_size = data.shape[0] - train_size

        # Set slicing parameters
        if flag == 'train':
            begin = 0
            end = train_size
        elif flag == 'val':
            begin = train_size - self.seq_len
            end = train_size + val_size
        else:
            begin = data.shape[0] - test_size - self.seq_len
            end = data.shape[0]

        self.scaler.fit(data)
        data = self.scaler.transform(data)

        # Input and output split
        self.data_x = data[begin:end, :]
        self.data_y = data[begin:end, :]

    def __len__(self):
        return self.data_x.shape[0] - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        s_begin = idx
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        return seq_x, seq_y

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Pred(Dataset):
    def __init__(self, xlsx_file, dataset_name, seq_len):
        """
            :param xlsx_file: HDF5 file path
            :param dataset_name: Dataset name storing time series data in the HDF5 file
            :param flag: 'train', 'val', 'test'
            :param size: [seq_len, label_len, pred_len]
        """
        self.xlsx_file = xlsx_file
        self.dataset_name = dataset_name
        self.seq_len = seq_len
        self.scaler = StandardScaler()

        # Open xlsx file
        df = pd.read_excel(self.xlsx_file, header=1)
        df = df.iloc[:, 1:]
        data = df.to_numpy()

        self.scaler.fit(data)
        self.data = self.scaler.transform(data)

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return self.data

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_hour(Dataset):
    def __init__(self, csv_path, dataset_name, flag, size, features, timeenc=1, freq='h'):
        # size [seq_len, label_len, pred_len]
        # self.args = args
        self.dataset_name = dataset_name
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]


        self.features = features
        # self.target = target
        # self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        # self.root_path = root_path
        self.csv_path = csv_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        # df_raw = pd.read_csv(os.path.join(self.root_path,
        #                                   self.csv_path))
        df_raw = pd.read_csv(self.csv_path)

        train_size = int(0.7 * df_raw.shape[0])
        test_size = int(0.2 * df_raw.shape[0])
        val_size = df_raw.shape[0] - train_size - test_size

        # border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        # border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]

        border1s = [0, train_size - self.seq_len, df_raw.shape[0] - test_size - self.seq_len]
        border2s = [train_size, train_size + val_size, df_raw.shape[0]]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        # if self.scale:
        train_data = df_data[border1s[0]:border2s[0]]
        self.scaler.fit(train_data.values)
        data = self.scaler.transform(df_data.values)
        # else:
        #     data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        # if self.set_type == 0 and self.args.augmentation_ratio > 0:
        #     self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)