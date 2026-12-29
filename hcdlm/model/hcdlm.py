"""HC-DLM: a text VAE (stage 1) and a scaffold-conditioned latent denoiser (stage 2).

x are the tokens of a sample (the solution for the puzzle tasks, whose quiz q conditions every part).
Stage 1 ("vae"): encoder + decoder,
    loss = CE(dec(z, q), x) + kl_weight * KL(q(z|q, x) || N(0, I)) + bert_weight * CE(dec(z_masked, q), x)[masked],
    z = mu + std * eps, z_masked the encoding of x with 15% of its tokens replaced by the mask embedding.
Stage 2 ("denoiser"): the encoder and decoder are frozen; the denoiser (and decoder_t) train,
    loss = flow_weight * MSE(pred_z0, z0) [+ decoder_t_weight * CE(decoder_t(sg(pred_z0), t, q), x)].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import LatentDecoder
from .encoder import LatentEncoder
from .flow import FlowNet
from .layers import init_weights


class HCDLM(nn.Module):
    def __init__(self, task, arch, stage: str, train_cfg=None):
        """``train_cfg``: the VAETrainConfig / DenoiserTrainConfig with the loss weights (training only)."""
        super().__init__()
        assert stage in ("vae", "denoiser")
        self.task, self.stage, self.train_cfg = task, stage, train_cfg
        self.encoder = LatentEncoder(task=task, arch=arch, bert_mask=stage == "vae")
        self.decoder = LatentDecoder(task=task, arch=arch)
        if stage == "denoiser":
            self.decoder_t = LatentDecoder(task=task, arch=arch, t_cond=True) if arch.decoder_t else None
            self.flow = FlowNet(task=task, arch=arch)
        init_weights(self)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.stage == "denoiser":              # frozen encoder/decoder stay in eval mode (no dropout)
            self.encoder.eval()
            self.decoder.eval()
        return self

    @torch.no_grad()
    def init_from_vae(self, vae_state: dict):
        """Stage 2 start: encoder and decoder from the stage-1 weights, frozen; decoder_t = a copy of the decoder."""
        enc = {k[len("encoder."):]: v for k, v in vae_state.items()
               if k.startswith("encoder.") and not k.startswith("encoder.bert_mask_embed")}
        dec = {k[len("decoder."):]: v for k, v in vae_state.items() if k.startswith("decoder.")}
        self.encoder.load_state_dict(enc, strict=True)
        self.decoder.load_state_dict(dec, strict=True)
        if self.decoder_t is not None:
            missing, unexpected = self.decoder_t.load_state_dict(dec, strict=False)
            assert not unexpected and all(k.startswith("t_embed.") for k in missing), (missing, unexpected)
            self.decoder_t.reset_zero_init()
        for p in list(self.encoder.parameters()) + list(self.decoder.parameters()):
            p.requires_grad_(False)

    @staticmethod
    def reparametrize(mu, std):
        return mu + torch.randn_like(std) * std

    def forward(self, tokens, quiz=None):
        """Training loss and a dict of detached scalars for logging."""
        cfg = self.train_cfg
        assert cfg is not None, "HCDLM.forward is the training loss; build the model with train_cfg"
        loss_fn = self._vae_loss if self.stage == "vae" else self._denoiser_loss
        return loss_fn(tokens=tokens, quiz=quiz, cfg=cfg)

    def _vae_loss(self, tokens, quiz, cfg):
        V = self.task.vocab_size
        mu, std = self.encoder(tokens=tokens, quiz=quiz)
        z = self.reparametrize(mu=mu, std=std)
        logits = self.decoder(z=z, quiz=quiz)
        rec = F.cross_entropy(logits.reshape(-1, V), tokens.reshape(-1))
        kl = 0.5 * (mu.pow(2) + std.pow(2) - 2 * torch.log(std + 1e-8) - 1).mean()
        mask = torch.rand(tokens.shape, device=tokens.device) < cfg.bert_mask_ratio
        mu_m, std_m = self.encoder(tokens=tokens, quiz=quiz, mask=mask)
        logits_m = self.decoder(z=self.reparametrize(mu=mu_m, std=std_m), quiz=quiz).reshape(-1, V)
        flat = mask.reshape(-1)
        bert = F.cross_entropy(logits_m[flat], tokens.reshape(-1)[flat])
        loss = rec + cfg.kl_weight * kl + cfg.bert_weight * bert
        acc = (logits.argmax(-1) == tokens).float().mean()
        return loss, {"rec_loss": rec.detach(), "kl": kl.detach(), "bert_loss": bert.detach(),
                      "token_acc": acc.detach()}

    def _denoiser_loss(self, tokens, quiz, cfg):
        with torch.no_grad():
            mu, std = self.encoder(tokens=tokens, quiz=quiz)
            z = self.reparametrize(mu=mu, std=std)
        fm, pred_z0, t = self.flow.loss(z=z, tokens=tokens, cfg=cfg, quiz=quiz)
        loss, metrics = cfg.flow_weight * fm, {"fm_loss": fm.detach()}
        if self.decoder_t is not None:
            h = self.decoder_t.hidden(z=pred_z0.detach().to(z.dtype), t=t, quiz=quiz)
            ce_t = self.decoder_t.head_ce(hidden=h, target=tokens)
            loss = loss + cfg.decoder_t_weight * ce_t
            metrics["decoder_t_loss"] = ce_t.detach()
        return loss, metrics

    @torch.no_grad()
    def latents(self, tokens, quiz=None):
        """z = mu + std * eps of the (frozen) encoder: the denoiser's training target."""
        mu, std = self.encoder(tokens=tokens, quiz=quiz)
        return self.reparametrize(mu=mu, std=std)
