import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

class SSA:
    def __init__(self, window_length):
        """
        window_length: Embedding dimension L, 1 < L < N/2
        """
        self.L = window_length
        self.traj_matrix = None
        self.U = None
        self.S = None
        self.Vt = None
        self.components = []
        self.residual = None

    def _embed(self, x):
        """
        Construct trajectory matrix: X = [x1...xL; x2...xL+1; ...; xK...xN]
        Matrix size L x K, K = N-L+1
        """
        N = len(x)
        K = N - self.L + 1
        X = np.column_stack([x[i:i+K] for i in range(self.L)])
        return X

    def _decompose(self, X):
        """
        Perform SVD on trajectory matrix: X = U * S * Vt
        """
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        return U, s, Vt

    def _diagonal_averaging(self, X_elem):
        """
        Perform diagonal averaging on each reconstructed matrix X_elem to obtain time series component
        """
        L, K = X_elem.shape
        N = L + K - 1
        result = np.zeros(N)
        counts = np.zeros(N)
        # Traverse diagonals
        for i in range(L):
            for j in range(K):
                result[i + j] += X_elem[i, j]
                counts[i + j] += 1
        return result / counts

    def decompose(self, x, n_components=None):
        """
        Perform SSA decomposition
        x: 1D original signal of length N
        n_components: number of leading singular value components to use, default is all
        Returns: list of components, each of length N, and residual
        """
        N = len(x)
        # 1. Embedding
        X = self._embed(x)
        self.traj_matrix = X
        # 2. SVD decomposition
        U, s, Vt = self._decompose(X)
        self.U, self.S, self.Vt = U, s, Vt
        # Determine number of components
        r = len(s) if n_components is None else min(n_components, len(s))
        # 3. Reconstruct each singular value component
        comps = []
        for i in range(r):
            Ui = U[:, i:i+1]           # L×1
            Vi = Vt[i:i+1, :]          # 1×K
            Xi = s[i] * (Ui @ Vi)      # L×K
            yi = self._diagonal_averaging(Xi)  # length N
            comps.append(yi)
        # 4. Residual = original - sum of all components
        comps = np.array(comps).T  # N×r
        recon = np.sum(comps, axis=1)
        residue = x - recon

        self.components = comps.T.tolist()  # Convert to [comp1, comp2, ...]
        self.residual = residue
        return self.components, self.residual

def read_csv_data(file_path, col_name):
    df = pd.read_csv(file_path)
    if col_name not in df.columns:
        raise KeyError(f"Column '{col_name}' does not exist!")
    signal = df[col_name].values
    return signal, df

def save_ssa_results(components, residue, output_file, original_df, col_name):
    df_out = pd.DataFrame()
    if 'date' in original_df.columns:
        df_out['date'] = original_df['date']
    # SSA components
    for i, comp in enumerate(components, start=1):
        df_out[f'SSA_{i}'] = comp
    df_out['Residual'] = residue
    # Original signal
    df_out[col_name] = original_df[col_name]
    df_out.to_csv(output_file, index=False)
    print(f"SSA results saved to: {output_file}")
    return df_out

def plot_ssa_results(components, residue, original_signal, pic_name):
    n = len(components)
    plt.figure(figsize=(12, 2 * (n + 2)))
    # Original signal
    plt.subplot(n + 2, 1, 1)
    plt.plot(original_signal, color='black')
    plt.title("Original Signal")
    # SSA components
    for i, comp in enumerate(components, start=1):
        plt.subplot(n + 2, 1, i + 1)
        plt.plot(comp, color='blue')
        plt.title(f"SSA Component {i}")
    # Residual
    plt.subplot(n + 2, 1, n + 2)
    plt.plot(residue, color='red')
    plt.title("Residual")
    plt.tight_layout()
    os.makedirs(os.path.dirname(pic_name), exist_ok=True)
    plt.savefig(pic_name)
    plt.show()

def main():
    # ---------- Configuration Parameters ----------
    name = "lyg"
    input_file  = f"dataset/data_{name}.csv"
    output_file = f"dataset/ssa_{name}.csv"
    pic_name    = f"pic/{name}_ssa.png"
    column_name = name        # Corresponding column name in CSV
    L = 50                    # Embedding dimension (adjustable based on N, recommended 1 < L < N/2)
    n_comp = 5                # Use top 5 principal components

    # 1. Read data
    signal, df = read_csv_data(input_file, column_name)
    print(f"Read {len(signal)} data points, using column '{column_name}' for SSA decomposition")

    # 2. Perform SSA decomposition
    print("Performing SSA decomposition...")
    ssa = SSA(window_length=L)
    imfs, residue = ssa.decompose(signal, n_components=n_comp)
    print(f"Decomposition complete, obtained {len(imfs)} components and 1 residual component")

    # 3. Save results
    save_ssa_results(imfs, residue, output_file, df, column_name)

    # 4. Visualize results
    plot_ssa_results(imfs, residue, signal, pic_name)


if __name__ == "__main__":
    main()