from hear21passt.base import get_basic_model, get_model_passt
from ..model_utils import ModelBaseClass
import torch.nn as nn
import torchaudio
import torch
import yaml
import pandas as pd
import timm

SAMPLE_RATE = 32000
LENGTH_IN_SAMPLES = int(5 * SAMPLE_RATE)  # burooj used 3 seconds
# LENGTH_IN_SAMPLES = int(10 * SAMPLE_RATE)

sz_float = 4  # size of a float
epsilon = 10e-8  # fudge factor for normalization


class AugmentMelSTFT(nn.Module):
    def __init__(
        self,
        n_mels=128,
        sr=48000,
        win_length=800,
        hopsize=320,
        n_fft=1024,
        freqm=48,
        timem=192,
        htk=False,
        fmin=0.0,
        fmax=None,
        norm=1,
        fmin_aug_range=1,
        fmax_aug_range=1000,
        norm_mean=4.5,
        norm_std=5.0,
        device='cpu'
    ):
        torch.nn.Module.__init__(self)
        # log-mel normalization: (melspec + norm_mean) / norm_std.
        # Defaults are the original PaSST "fast normalization" values; models
        # trained with different statistics (e.g. FrogSet) must pass their own.
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        # adapted from: https://github.com/CPJKU/kagglebirds2020/commit/70f8308b39011b09d41eb0f4ace5aa7d2b0e806e
        # Similar config to the spectrograms used in AST: https://github.com/YuanGongND/ast

        self.training = False
        self.device = device
        self.win_length = win_length
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.sr = sr
        self.htk = htk
        self.fmin = fmin
        if fmax is None:
            fmax = sr // 2 - fmax_aug_range // 2
            print(f"Warning: FMAX is None setting to {fmax} ")
        self.fmax = fmax
        self.norm = norm
        self.hopsize = hopsize
        self.register_buffer(
            "window", torch.hann_window(win_length, periodic=False), persistent=False
        )
        assert (
            fmin_aug_range >= 1
        ), f"fmin_aug_range={fmin_aug_range} should be >=1; 1 means no augmentation"
        assert (
            fmin_aug_range >= 1
        ), f"fmax_aug_range={fmax_aug_range} should be >=1; 1 means no augmentation"
        self.fmin_aug_range = fmin_aug_range
        self.fmax_aug_range = fmax_aug_range

        self.register_buffer(
            "preemphasis_coefficient", torch.as_tensor([[[-0.97, 1]]]), persistent=False
        )
        if freqm == 0:
            self.freqm = torch.nn.Identity()
        else:
            self.freqm = torchaudio.transforms.FrequencyMasking(freqm, iid_masks=True)
        if timem == 0:
            self.timem = torch.nn.Identity()
        else:
            self.timem = torchaudio.transforms.TimeMasking(timem, iid_masks=True)
            
    def forward(self, x):

        x = nn.functional.conv1d(x.unsqueeze(1), self.preemphasis_coefficient).squeeze(
            1
        )
        x = torch.stft(
            x,
            self.n_fft,
            hop_length=self.hopsize,
            win_length=self.win_length,
            center=True,
            normalized=False,
            window=self.window,
            return_complex=True,
        )
        x = torch.view_as_real(x)
        x = (x**2).sum(dim=-1)  # power mag
        # Burooj still uses code with randint that produces non-deterministic outputs
        fmin = self.fmin + torch.randint(self.fmin_aug_range, (1,)).item()
        fmax = (
            self.fmax
            + self.fmax_aug_range // 2
            -500
            - torch.randint(self.fmax_aug_range, (1,)).item()
        )
        # don't augment eval data
        if not self.training:
            fmin = self.fmin
            fmax = self.fmax

        mel_basis, _ = torchaudio.compliance.kaldi.get_mel_banks(
            self.n_mels,
            self.n_fft,
            self.sr,
            fmin,
            fmax,
            vtln_low=100.0,
            vtln_high=-500.0,
            vtln_warp_factor=1.0,
        )
        mel_basis = torch.as_tensor(
            torch.nn.functional.pad(mel_basis, (0, 1), mode="constant", value=0),
            device=x.device,
        )
        with torch.amp.autocast(enabled=False, device_type=self.device):
            melspec = torch.matmul(mel_basis, x)

        melspec = (melspec + 0.00001).log()

        # if self.training:
        # melspec = self.freqm(melspec)
        # melspec = self.timem(melspec)

        melspec = (melspec + self.norm_mean) / self.norm_std

        return melspec

    def extra_repr(self):
        return "winsize={}, hopsize={}".format(self.win_length, self.hopsize)

class EfficientNetWrapper_dual_head(nn.Module):
    #def __init__(self, num_species: int, num_genus: int, mel: nn.Module, pretrained: bool = True):
    def __init__(self, num_species: int, pretrained: bool = True):    
        super().__init__()
        self.backbone = timm.create_model(
            'efficientnet_b3',
            in_chans=1,
            pretrained=pretrained,
            num_classes=0,  # strips the classifier, returns pooled embedding
        )
        embed_dim = self.backbone.num_features  # 1536 for efficientnet_b3

        # Genus head predicts directly off the shared embedding, same as ChiroEcho
        self.species_head = nn.Linear(embed_dim, num_species)

class Model(ModelBaseClass):        
        
    def __init__(self, **kwargs):    
        super().__init__(
            sr=SAMPLE_RATE, segment_length=LENGTH_IN_SAMPLES, **kwargs
        )
        # num_species: int, mel: nn.Module, pretrained: bool = True
        self.preprocessor = AugmentMelSTFT(
                n_mels=128,
                sr=SAMPLE_RATE,
                win_length=800,
                hopsize=320,
                n_fft=1024,
                freqm=48,
                timem=192,
                htk=False,
                fmin=100,
                fmax=None,
                norm=1,
                fmin_aug_range=10,
                fmax_aug_range=2000,
                norm_mean=5.20, 
                norm_std=4.29,
                device=self.device
            )

        self.model = EfficientNetWrapper_dual_head(
                num_species=37, pretrained=False
                )
        #self.genus_head = nn.Linear(embed_dim, num_genus)
        ckpnt = torch.load(
            self.model_base_path / "frogecho/frogecho.pt",
            # weights_only=True,
            map_location=torch.device(self.device),
        )
        # state = torch.load(ckpnt, map_location=self.device)
        state = {k: v for k, v in ckpnt.items() if not k.startswith("genus_head.")}
        # state = {k.replace('backbone.', ''): v for k, v in state.items() if not k.startswith("backbone.")}
        self.model.load_state_dict(state, strict=True)
        
        self.model = self.model.to(self.device)
        self.model.preprocessor = self.preprocessor.to(self.device)
        # self.model.species_head = self.species_head.to(self.device)
        
        self.model.eval()
        class_file_path = (
            self.model_utils_base_path / "frogecho/list_FrogEcho.csv"
        )
        df = pd.read_csv(class_file_path, header=None)
        self.classes = df.iloc[:, 1].values.tolist()

    # def forward(self, x):
    #     x = self.preprocessor(x)
    #     x = x.unsqueeze(1)
    #     embedding = self.backbone(x)  # (batch, embed_dim)
    #     # logits, _ = self.forward_with_embedding(x, emb)
    #     return embedding

    # def classifier_prediction(self, embedding):
    #     """Return (logits, embedding); the embedding is the pooled backbone
    #     output shared by the heads, shape (batch, embed_dim)."""

    #     #return self.species_head(emb), self.genus_head(emb)
    #     return self.species_head(embedding)

    def preprocess(self, audio):
        """
        Convert the audio samples to a mel spectrogram.

        Parameters
        ----------
        audio : torch.Tensor
            audio samples to be preprocessed

        Returns
        -------
        torch.Tensor
            mel spectrogram
        """
        audio = audio.to(self.device)
        return self.preprocessor(audio)

    @torch.inference_mode()
    def __call__(self, input):
        """
        Run the model on the input spectrogram.

        Parameters
        ----------
        input : torch.Tensor
            input mel spectrogram

        Returns
        -------
        torch.Tensor
            model features
        """
        embeddings = self.model.backbone(input.unsqueeze(1))
        return embeddings

    def classifier_predictions(self, embeddings):
        """
        Return the sigmoid class probabilities from the last call.

        Parameters
        ----------
        embeddings : torch.Tensor
            embeddings from the last model call (unused)

        Returns
        -------
        torch.Tensor
            sigmoid class probabilities
        """
        logits = self.model.species_head(embeddings)
        probs = torch.sigmoid(logits)
        return probs
