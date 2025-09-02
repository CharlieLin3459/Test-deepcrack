from pprint import pprint
import os
import setproctitle

class Config:
    name = 'DeepCrack_CT260_FT1'

    gpu_id = '0,1,2,3'

    setproctitle.setproctitle("%s" % name)

    # path
    train_data_path = 'data/train_index.txt'
    val_data_path = 'data/test_index.txt'
    checkpoint_path = 'checkpoints'
    log_path = 'log'
    saver_path = os.path.join(checkpoint_path, name)
    max_save = 20

    # visdom
    vis_env = 'DeepCrack'
    port = 8097
    vis_train_loss_every = 40
    vis_train_acc_every = 40
    vis_train_img_every = 120
    val_every = 200

    # training
    epoch = 40                    # As required by client
    pretrained_model = 'checkpoints/DeepCrack_CT260_FT1.pth'       
    weight_decay = 1e-4          # Regularization to prevent overfitting
    lr_decay = 0.1               # Learning rate decay factor
    lr = 1e-3                    # Standard initial learning rate
    momentum = 0.9               # Only used if Adam is False
    use_adam = True              # Adam generally performs well with fewer hyperparameters
    train_batch_size = 8         # Safe for modest memory (adjust if OOM)
    val_batch_size = 4           # Common choice
    test_batch_size = 4          # Common choice


    acc_sigmoid_th = 0.5
    pos_pixel_weight = 1

    # checkpointer
    save_format = ''
    save_acc = -1
    save_pos_acc = -1

    def _parse(self, kwargs):
        state_dict = self._state_dict()
        for k, v in kwargs.items():
            if k not in state_dict:
                raise ValueError('UnKnown Option: "--%s"' % k)
            setattr(self, k, v)

        print('======user config========')
        pprint(self._state_dict())
        print('==========end============')

    def _state_dict(self):
        return {k: getattr(self, k) for k, _ in Config.__dict__.items() \
                if not k.startswith('_')}

    def show(self):
        print('======user config========')
        pprint(self._state_dict())
        print('==========end============')
