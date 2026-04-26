
import torch

class UNet128(torch.nn.Module):
    """Takes in patches of 128^2 RGB, returns 88^2"""

    def __init__(self, out_channels=2):
        super().__init__()

        # Learnable
        self.conv1A = torch.nn.Conv2d(3, 8, 3)
        self.conv1B = torch.nn.Conv2d(8, 8, 3)
        self.conv2A = torch.nn.Conv2d(8, 16, 3)
        self.conv2B = torch.nn.Conv2d(16, 16, 3)
        self.conv3A = torch.nn.Conv2d(16, 32, 3)
        self.conv3B = torch.nn.Conv2d(32, 32, 3)
        self.conv4A = torch.nn.Conv2d(32, 16, 3)
        self.conv4B = torch.nn.Conv2d(16, 16, 3)
        self.conv5A = torch.nn.Conv2d(16, 8, 3)
        self.conv5B = torch.nn.Conv2d(8, 8, 3)
        self.convfinal = torch.nn.Conv2d(8, out_channels, 1)
        self.convtrans34 = torch.nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.convtrans45 = torch.nn.ConvTranspose2d(16, 8, 2, stride=2)

        # Convenience
        self.relu = torch.nn.ReLU()
        self.pool = torch.nn.MaxPool2d(2, 2)

    def forward(self, x):

        # Down, keeping layer outputs we'll need later.
        l1 = self.relu(self.conv1B(self.relu(self.conv1A(x))))
        l2 = self.relu(self.conv2B(self.relu(self.conv2A(self.pool(l1)))))
        out = self.relu(self.conv3B(self.relu(self.conv3A(self.pool(l2)))))

        # Up, now we overwrite out in each step.
        out = torch.cat([self.convtrans34(out), l2[:,:,4:-4,4:-4]], dim=1)
        out = self.relu(self.conv4B(self.relu(self.conv4A(out))))
        out = torch.cat([self.convtrans45(out), l1[:,:,16:-16,16:-16]], dim=1)
        out = self.relu(self.conv5B(self.relu(self.conv5A(out))))

         # Finishing
        out = self.convfinal(out)

        return out