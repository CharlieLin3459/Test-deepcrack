from data.dataset import readIndex, dataReadPip, loadedDataset
from model.deepcrack import DeepCrack
from trainer import DeepCrackTrainer
import cv2
from tqdm import tqdm
import numpy as np
import torch
import os

os.environ["CUDA_VISIBLE_DEVICES"] = '0'


def test(test_data_path='data/test_index.txt',
         save_path='deepcrack_results/',
         pretrained_model='checkpoints/DeepCrack_CT260_FT1.pth'):

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    test_pipeline = dataReadPip(transforms=None)
    test_list = readIndex(test_data_path)
    test_dataset = loadedDataset(test_list, preprocess=test_pipeline)

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=1, shuffle=False, num_workers=0, drop_last=False
    )

    # ------------ Set device ------------ #
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0

    # ------------ Load model ------------ #
    model = DeepCrack()
    if num_gpu > 1:
        model = torch.nn.DataParallel(model, device_ids=range(num_gpu))
    model.to(device)

    trainer = DeepCrackTrainer(model)
    model.load_state_dict(trainer.saver.load(pretrained_model, multi_gpu=(num_gpu > 1)))
    model.eval()

    # ------------ Run Inference ------------ #
    with torch.no_grad():
        for names, (img, lab) in tqdm(zip(test_list, test_loader), total=len(test_list)):
            test_data = img.float().to(device)
            test_target = lab.float().to(device)

            test_pred = trainer.val_op(test_data, test_target)
            test_pred = torch.sigmoid(test_pred[0].cpu().squeeze())

            # save_pred = torch.zeros((512 * 2, 512))
            # save_pred[:512, :] = test_pred
            # save_pred[512:, :] = lab.squeeze()

            save_pred = torch.zeros((448 * 2, 448))     # Match output size
            save_pred[:448, :] = test_pred
            save_pred[448:, :] = lab.squeeze()

            save_name = os.path.join(save_path, os.path.split(names[1])[1])
            save_pred = save_pred.numpy() * 255
            cv2.imwrite(save_name, save_pred.astype(np.uint8))


if __name__ == '__main__':
    test()
