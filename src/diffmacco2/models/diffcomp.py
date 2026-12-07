from torch import nn
from ..data.phrases import encode_phrase_batch
from .css import css_features
from .psm import PSM
from .masked_visual_encoder import masked_visual_features
from .dac import compose
from .losses import all_losses


class DiffComp(nn.Module):
    def __init__(self, backbone, config):
        super().__init__()
        self.backbone = backbone
        self.config = config
        self.psm = PSM(config["psm"]["scale_init"], config["psm"]["bias_init"])

    def superpatches(self, images):
        return css_features(self.backbone, images, self.config["css"]["size"], self.config["css"]["chunk_size"])

    def forward_train(self, images, captions, phrases, tau):
        original = self.backbone.encode_image(images)
        local = self.superpatches(images)
        text = self.backbone.encode_text(self.backbone.tokenizer(captions).to(images.device))
        phrase_features, valid = encode_phrase_batch(phrases, self.backbone.tokenizer,
                                                     self.backbone.encode_text, images.device)
        selection = self.psm(phrase_features, local, valid, tau)
        differentiated = masked_visual_features(self.backbone, images, selection["mask"], self.config["css"]["size"])
        composed = compose(differentiated, local, text, selection["mask"], **self.config["dac"])
        return all_losses(composed, original, selection, tau, self.config["psm"]["rho"])

    def forward_inference(self, images, modification_text):
        # PSM and masked_visual_features deliberately absent in this path.
        original = self.backbone.encode_image(images)
        local = self.superpatches(images)
        text = self.backbone.encode_text(self.backbone.tokenizer(modification_text).to(images.device))
        return compose(original, local, text, **self.config["dac"])
