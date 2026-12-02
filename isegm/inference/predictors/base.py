import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor

from isegm.inference.transforms.flip import AddHorizontalFlip


class BasePredictor:
    """Whole-frame RITM prediction from the saved probability plane and signed clicks."""

    def __init__(self, model, device, rgb):
        self.net = model
        self.device = device
        self.image = to_tensor(rgb).to(device).unsqueeze(0)
        self.flip = AddHorizontalFlip()

    def get_prediction(self, clicks, prev_mask):
        image = torch.cat((self.image, prev_mask), dim=1)
        batch, click_lists = self.flip.transform(image, [clicks])
        logits = self.net(batch, self.get_points_nd(click_lists))['instances']
        logits = F.interpolate(logits, size=batch.shape[2:], mode='bilinear', align_corners=True)
        return self.flip.inv_transform(logits).sigmoid().cpu().numpy()[0, 0]

    def get_points_nd(self, clicks_lists):
        total_clicks = []
        num_pos_clicks = [sum(x.is_positive for x in clicks_list) for clicks_list in clicks_lists]
        num_neg_clicks = [len(clicks_list) - num_pos for clicks_list, num_pos in zip(clicks_lists, num_pos_clicks)]
        num_max_points = max(num_pos_clicks + num_neg_clicks)
        num_max_points = max(1, num_max_points)

        for clicks_list in clicks_lists:
            pos_clicks = [click.coords_and_indx for click in clicks_list if click.is_positive]
            pos_clicks = pos_clicks + (num_max_points - len(pos_clicks)) * [(-1, -1, -1)]

            neg_clicks = [click.coords_and_indx for click in clicks_list if not click.is_positive]
            neg_clicks = neg_clicks + (num_max_points - len(neg_clicks)) * [(-1, -1, -1)]
            total_clicks.append(pos_clicks + neg_clicks)

        return torch.tensor(total_clicks, device=self.device)
