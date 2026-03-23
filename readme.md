# Dataset configuration
    1. Data can be provided on demand, please contact: chengxiangju@scut.edu.cn
    2. Put the data into the "dataset" folder path

# Environment configuration
    1. Copy the installation link on the pytorch official website and install the pytorch environment at: https://pytorch.org/
    2. pip install pyyaml==6.0.3 scikit-learn==1.7.2 pandas==2.3.3 tqdm==4.67.3 matplotlib==3.7.5

# Use steps
    1. open ssa.py and modify the name of the site to be decomposed in the main function. After running ssa.py, the decomposed data and spectrum diagram are saved in the dataset and PIC folders respectively
    2. open train.py and set parameters in the main function. After running train.py, the results will be saved in the runs/train folder (which can be modified through the project parameter)
    3. open test.py and set parameters in the main function. After running test.py, the results will be saved in the runs/test folder (which can be modified through the project parameter)

# SSA Decompose
    python SSA.py

# Training command
    python train.py

# Testing command
    python test.py
