from torch import nn
from models.Temporal_Model import *
from models.Prompt_Learner import *
from models.mi_estimator import MIEstimator
from clip import clip
import torch
import torch.nn.functional as F


class GenerateModel(nn.Module):
    def __init__(self, input_text, clip_model, args):
        super().__init__()
        self.args = args

        # --- Prompts ---
        self.prompt_learner = PromptLearner(input_text, clip_model, args)
        self.hand_crafted_prompts = input_text
        
        # Tokenize on CPU first (since clip_model is on CPU during init)
        tokenized_prompts = clip.tokenize(self.hand_crafted_prompts)
        self.register_buffer("tokenized_hand_crafted_prompts", tokenized_prompts)

        # --- Encoders ---
        self.text_encoder = TextEncoder(clip_model)
        self.image_encoder = clip_model.visual

        # --- Hand-crafted token embedding (frozen) ---
        # Compute on CPU, then register as buffer
        with torch.no_grad():
            embedding = clip_model.token_embedding(
                self.tokenized_hand_crafted_prompts
            ).type(clip_model.dtype)
        self.register_buffer("hand_crafted_embedding", embedding)

        # Fuse face+body -> 1024 then project -> 512
        self.project_fc = nn.Linear(1024, 512)
        self.dtype = clip_model.dtype  # often float16

        # --- Temporal Models ---
        self.temporal_net = Temporal_Transformer_Cls(
            num_patches=16,
            input_dim=512,
            depth=args.temporal_layers,
            heads=8,
            mlp_dim=1024,
            dim_head=64,
        )

        self.temporal_net_body = Temporal_Transformer_Cls(
            num_patches=16,
            input_dim=512,
            depth=args.temporal_layers,
            heads=8,
            mlp_dim=1024,
            dim_head=64,
        )

        # --- MI Estimator ---
        self.mi_estimator = MIEstimator(
            feature_dim=clip_model.text_projection.shape[1]
        )

        # ✅ CLIP-style logit scaling (learnable)
        # clip_model.logit_scale là nn.Parameter (scalar, log-space)
        self.logit_scale = clip_model.logit_scale

        # Optional: fixed temperature override (if args.tau is set)
        # NOTE: tau càng nhỏ => logits càng lớn => dễ collapse
        self.tau = float(getattr(args, "tau", 0.0))  # 0.0 = do not override

        # ✅ Check if we need the Hand-crafted branch (View 2)
        # We only need it if we are using MI loss or DC loss.
        self.use_handcrafted_branch = (
            getattr(args, "lambda_mi", 0.0) > 0.0 or
            getattr(args, "lambda_dc", 0.0) > 0.0
        )

    def forward(self, image_face, image_body, return_dict: bool = True):
        ################# Visual Part #################
        # Face
        n, t, c, h, w = image_face.shape
        image_face = image_face.contiguous().view(-1, c, h, w)
        face_feat = self.image_encoder(image_face.type(self.dtype))
        face_feat = face_feat.contiguous().view(n, t, -1)
        video_face_features = self.temporal_net(face_feat)

        # Body
        n, t, c, h, w = image_body.shape
        image_body = image_body.contiguous().view(-1, c, h, w)
        body_feat = self.image_encoder(image_body.type(self.dtype))
        body_feat = body_feat.contiguous().view(n, t, -1)
        video_body_features = self.temporal_net_body(body_feat)

        # Fuse
        video_features = torch.cat((video_face_features, video_body_features), dim=-1)
        video_features = self.project_fc(video_features)
        video_features = video_features / (video_features.norm(dim=-1, keepdim=True) + 1e-6)

        ################# Text Part (Dual View) #################
        # 1) Learnable prompts (ALWAYS needed for classification)
        learnable_prompts = self.prompt_learner()
        tokenized_learnable_prompts = self.prompt_learner.tokenized_prompts
        learnable_text_features = self.text_encoder(
            learnable_prompts, tokenized_learnable_prompts
        )
        learnable_text_features = learnable_text_features / (
            learnable_text_features.norm(dim=-1, keepdim=True) + 1e-6
        )
        if learnable_text_features.dtype != video_features.dtype:
            learnable_text_features = learnable_text_features.to(video_features.dtype)

        # 2) Hand-crafted prompts (ONLY needed if MI or DC > 0)
        hand_crafted_text_features = None
        logits_hand = None
        probs_hand = None

        if self.use_handcrafted_branch:
            hand_crafted_text_features = self.text_encoder(
                self.hand_crafted_embedding, self.tokenized_hand_crafted_prompts
            )
            hand_crafted_text_features = hand_crafted_text_features / (
                hand_crafted_text_features.norm(dim=-1, keepdim=True) + 1e-6
            )
            if hand_crafted_text_features.dtype != video_features.dtype:
                hand_crafted_text_features = hand_crafted_text_features.to(video_features.dtype)

        ################# ✅ CLIP-style Logits #################
        # scale = exp(logit_scale) and clamp for stability
        scale = self.logit_scale.exp().clamp(1e-3, 100.0)

        # Optional override by tau (fixed temperature)
        if self.tau and self.tau > 0:
            scale = torch.tensor(1.0 / self.tau, device=video_features.device, dtype=video_features.dtype)

        # view-specific logits: (B,D) @ (C,D)^T -> (B,C)
        logits_learnable = scale * (video_features @ learnable_text_features.t())
        probs_learnable = F.softmax(logits_learnable, dim=-1)

        if self.use_handcrafted_branch and hand_crafted_text_features is not None:
            logits_hand = scale * (video_features @ hand_crafted_text_features.t())
            probs_hand = F.softmax(logits_hand, dim=-1)

        if not return_dict:
            # Note: This legacy return signature might need adjustment if callers expect 3 values always.
            # But currently Trainer uses the dict return.
            return logits_learnable, learnable_text_features, hand_crafted_text_features

        return {
            "logits": logits_learnable,                  # CE uses this
            "logits_learnable": logits_learnable,
            "logits_hand": logits_hand,
            "probs_learnable": probs_learnable,
            "probs_hand": probs_hand,
            "video_features": video_features,
            "learnable_text_features": learnable_text_features,
            "hand_crafted_text_features": hand_crafted_text_features,
        }