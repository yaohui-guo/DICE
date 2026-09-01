import torch
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ExponentialLR,
    StepLR,
    ReduceLROnPlateau
)


class LearningRateScheduler:
    def __init__(self, optimizer, scheduler_type='exponential', **kwargs):
        self.optimizer = optimizer
        self.scheduler_type = scheduler_type
        self.scheduler = self._create_scheduler(** kwargs)
        self.lr_history = [self.get_current_lr()]

    def _create_scheduler(self, **kwargs):
        if self.scheduler_type == 'cosine':
            return CosineAnnealingLR(
                self.optimizer,
                T_max=kwargs.get('T_max', 10),
                eta_min=kwargs.get('eta_min', 1e-7)
            )
        elif self.scheduler_type == 'exponential':
            return ExponentialLR(
                self.optimizer,
                gamma=kwargs.get('gamma', 0.9)
            )
        elif self.scheduler_type == 'step':
            return StepLR(
                self.optimizer,
                step_size=kwargs.get('step_size', 3),
                gamma=kwargs.get('gamma', 0.5)
            )
        elif self.scheduler_type == 'plateau':
            return ReduceLROnPlateau(
                self.optimizer,
                mode=kwargs.get('mode', 'min'),
                factor=kwargs.get('factor', 0.5),
                patience=kwargs.get('patience', 3),
                verbose=True
            )
        else:
            raise ValueError(f"Unsupported scheduler: {self.scheduler_type}")

    def step(self, metric=None):
        if self.scheduler_type == 'plateau':
            self.scheduler.step(metric)
        else:
            self.scheduler.step()
        self.lr_history.append(self.get_current_lr())

    def get_current_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def plot_lr_curve(self, save_path=None):
        import matplotlib.pyplot as plt
        import numpy as np

        epochs = np.arange(len(self.lr_history))
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, self.lr_history, linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title(f'LR Curve ({self.scheduler_type.capitalize()})')
        plt.yscale('log')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
        plt.close()


def visualize_lr_strategies(initial_lr=1e-5, total_epochs=10):
    import matplotlib.pyplot as plt

    mock_optimizer = torch.optim.AdamW([torch.tensor(0.0)], lr=initial_lr)
    strategies = {
        'exponential': LearningRateScheduler(mock_optimizer, 'exponential'),
        'cosine': LearningRateScheduler(mock_optimizer, 'cosine', T_max=total_epochs),
        'step': LearningRateScheduler(mock_optimizer, 'step', step_size=3)
    }
    
    for epoch in range(total_epochs):
        for scheduler in strategies.values():
            scheduler.optimizer.param_groups[0]['lr'] = initial_lr
            scheduler.scheduler.last_epoch = epoch
            scheduler.step()
    
    plt.figure(figsize=(12, 7))
    for name, scheduler in strategies.items():
        plt.plot(range(len(scheduler.lr_history)), scheduler.lr_history, label=name.capitalize())
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('LR Strategies Comparison')
    plt.yscale('log')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('lr_strategies_comparison.png', dpi=300)
    plt.close()


if __name__ == '__main__':
    visualize_lr_strategies(initial_lr=1e-5, total_epochs=20)
