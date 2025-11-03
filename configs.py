import configparser

class Config:
    def __init__(self, config_path):
        config = configparser.ConfigParser()
        config.read(config_path)

        # TRAIN
        train_config = config['TRAIN'] if 'TRAIN' in config else {}
        self.batch_size = int(train_config.get('BATCH_SIZE', 1))
        self.max_epochs = int(train_config.get('MAX_EPOCHS', 1))
        self.log_interval = int(train_config.get('LOG_INTERVAL', 1))
        self.num_samples = int(train_config.get('NUM_SAMPLES', 1))
        self.drop_p = float(train_config.get('DROP_P', 0.0))

        # OPTIMIZER
        opt_config = config['OPTIMIZER'] if 'OPTIMIZER' in config else {}
        self.init_lr = float(opt_config.get('INIT_LR', 0.001))
        self.adam_eps = float(opt_config.get('ADAM_EPS', 1e-8))
        self.adam_weight_decay = float(opt_config.get('ADAM_WEIGHT_DECAY', 0.0))

        # GCN
        gcn_config = config['GCN'] if 'GCN' in config else {}
        self.hidden_size = int(gcn_config.get('HIDDEN_SIZE', 256))
        self.num_stages = int(gcn_config.get('NUM_STAGES', 3))

    def __str__(self):
        return 'bs={}_ns={}_drop={}_lr={}_eps={}_wd={}'.format(
            self.batch_size, self.num_samples, self.drop_p,
            self.init_lr, self.adam_eps, self.adam_weight_decay
        )
