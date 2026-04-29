"""
Adapted from code for
"CryoDRGN: reconstruction of heterogeneous cryo-EM structures using neural networks" by Zhong et al. (2021)
https://github.com/ml-struct-bio/cryodrgn/
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# from typing import Optional, Tuple, Type, Sequence, Any, Dict
from typing import Optional, Union, List, Dict, Sequence, Iterable, Collection, Callable
import itertools

import lattice
import utils
import functools
# from third_party.ops import grid_sample
import tinycudann as tcnn
import random
import os, sys, math

log = utils.log
BOX_OFFSETS = [[[i,j,k] for i in [0, 1] for j in [0, 1] for k in [0, 1]]]

def unparallelize(model):
    if isinstance(model, nn.DataParallel) or isinstance(model, nn.parallel.DistributedDataParallel):
        # print(1)
        return model.module
    # print(2)
    return model


class HetOnlyVAE(nn.Module):
    # No pose inference
    def __init__(
        self,
        lattice,  # Lattice object
        qlayers,
        qdim,
        players,
        pdim,
        in_dim,
        zdim=1,
        encode_mode="mlp",
        enc_mask=None,
        enc_type="geom_ft",
        enc_dim=None,
        activation=nn.ReLU,
        feat_sigma=None,
    ):
        super(HetOnlyVAE, self).__init__()
        self.lattice = lattice
        self.zdim = zdim
        self.in_dim = in_dim
        self.enc_mask = enc_mask
        if encode_mode == "conv":
            self.encoder = ConvEncoder(in_dim, qdim, zdim * 2)
        elif encode_mode == "resid":
            self.encoder = ResidLinearMLP(
                in_dim,
                qlayers,
                qdim,
                zdim * 2,
                activation,  # nlayers  # hidden_dim  # out_dim
            )
        elif encode_mode == "mlp":
            self.encoder = MLP(
                in_dim, qlayers, qdim, zdim * 2, activation  # hidden_dim  # out_dim
            )  # in_dim -> hidden_dim
        else:
            raise RuntimeError("Encoder mode {} not recognized".format(encode_mode))
        self.encode_mode = encode_mode
        self.decoder = get_decoder(
            3 + zdim,
            lattice.D,
            players,
            pdim,
            enc_type,
            enc_dim,
            activation,
            feat_sigma,
        )

    @classmethod
    def load(self, config, weights=None, device=None):
        """Instantiate a model from a config.pkl

        Inputs:
            config (str, dict): Path to config.pkl or loaded config.pkl
            weights (str): Path to weights.pkl
            device: torch.device object

        Returns:
            HetOnlyVAE instance, Lattice instance
        """
        cfg = utils.load_pkl(config) if type(config) is str else config
        c = cfg["lattice_args"]
        D=c["D"]
        lat = lattice.Lattice(c["D"], extent=c["extent"], device=device)
        c = cfg["model_args"]
        if c["enc_mask"] > 0:
            mask = lat.get_sphere_mask(c["enc_mask"])
            enc_mask = mask.view(D,D,D).sum(-1)>0
            in_dim = int(enc_mask.sum())
        else:
            assert c["enc_mask"] == -1
            enc_mask = None
            in_dim = lat.D**2
        activation = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU}[c["activation"]]
        model = HetOnlyVAE(
            lat,
            c["qlayers"],
            c["qdim"],
            c["players"],
            c["pdim"],
            in_dim,
            c["zdim"],
            encode_mode=c["encode_mode"],
            enc_mask=enc_mask,
            enc_type=c["pe_type"],
            enc_dim=c["pe_dim"],
            domain=c["domain"],
            activation=activation,
            feat_sigma=c["feat_sigma"],
        )
        if weights is not None:
            ckpt = torch.load(weights)
            model.load_state_dict(ckpt["model_state_dict"])
        if device is not None:
            model.to(device)
        return model, lat

    def reparameterize(self, mu, logvar):
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def encode(self, img):
        if self.enc_mask is not None:
            img = img[:, self.enc_mask]
        elif self.encode_mode == 'conv':
            img = img[:,None]
        else:
            img = img.view(img.shape[0], -1)
        z = self.encoder(img)
        return z[:, : self.zdim], z[:, self.zdim :]

    def cat_z(self, coords, z):
        """
        coords: Bx...x3
        z: Bxzdim
        """
        assert coords.size(0) == z.size(0)
        z = z.view(z.size(0), *([1] * (coords.ndimension() - 2)), self.zdim)
        z = torch.cat((coords, z.expand(*coords.shape[:-1], self.zdim)), dim=-1)
        return z

    def decode(self, coords, mask=None, z=None):
        """
        coords: BxNx3 image coordinates
        z: Bxzdim latent coordinate
        """
        if z is not None:
            coords = self.cat_z(coords, z)
        return self.decoder(coords, mask=mask)

    # Need forward func for DataParallel -- TODO: refactor
    def forward(self, img=None, coords=None, mask=None, encode_only=False, z=None):
        if img is not None:
            z_mu, z_logvar = self.encode(img)
            z = self.reparameterize(z_mu, z_logvar)
        else:
            z_mu = z
            z_logvar = None
        if encode_only:
            return z_mu, z_logvar
        else:
            recon = self.decode(coords, mask=mask, z=z)
            return recon, z_mu, z_logvar


def load_decoder(config, weights=None, device=None):
    """
    Instantiate a decoder model from a config.pkl

    Inputs:
        config (str, dict): Path to config.pkl or loaded config.pkl
        weights (str): Path to weights.pkl
        device: torch.device object

    Returns a decoder model
    """
    cfg = utils.load_pkl(config) if type(config) is str else config
    c = cfg["model_args"]
    D = cfg["lattice_args"]["D"]
    activation = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU}[c["activation"]]
    model = get_decoder(
        3,
        D,
        c["layers"],
        c["dim"],
        c["domain"],
        c["pe_type"],
        c["pe_dim"],
        activation,
        c["feat_sigma"],
    )
    if weights is not None:
        ckpt = torch.load(weights)
        model.load_state_dict(ckpt["model_state_dict"])
    if device is not None:
        model.to(device)
    return model


def get_decoder(
    in_dim,
    D,
    layers,
    dim,
    enc_type,
    enc_dim=None,
    activation=nn.ReLU,
    feat_sigma=None,
):
    return PositionalDecoder(
        in_dim,
        D,
        layers,
        dim,
        activation,
        enc_type=enc_type,
        enc_dim=enc_dim,
        feat_sigma=feat_sigma,
    )


def sine_init(m, w0=30):
    with torch.no_grad():
        if hasattr(m, 'weight'):
            num_input = m.weight.size(-1)
            m.weight.uniform_(-np.sqrt(6 / num_input) / w0, np.sqrt(6 / num_input) / w0)


def first_layer_sine_init(m):
    with torch.no_grad():
        if hasattr(m, 'weight'):
            num_input = m.weight.size(-1)
            m.weight.uniform_(-1 / num_input, 1 / num_input)


class FirstSine(nn.Module):

    def __init__(self, w0=20):
        """
        Initialization of the first sine nonlinearity.

        Parameters
        ----------
        w0: float
        """
        super().__init__()
        self.w0 = torch.tensor(w0)

    def forward(self, input):
        return torch.sin(self.w0 * input)


class Sine(nn.Module):

    def __init__(self, w0=20.0):
        """
        Initialization of sine nonlinearity.

        Parameters
        ----------
        w0: float
        """
        super().__init__()
        self.w0 = torch.tensor(w0)

    def forward(self, input):
        return torch.sin(self.w0 * input)


class SIREN(nn.Module):

    def __init__(self, in_features, out_features, num_hidden_layers, hidden_features, outermost_linear=True, w0=1):
        """
        Initialization of a SIREN.

        Parameters
        ----------
        in_features: int
        out_features: int
        num_hidden_layers: int
        hidden_features: int
        outermost_linear: bool
        w0: float
        """
        super(SIREN, self).__init__()

        nl = Sine(w0)
        first_nl = FirstSine(w0)
        self.weight_init = functools.partial(sine_init, w0=w0)
        self.first_layer_init = first_layer_sine_init

        self.net = []
        self.net.append(nn.Sequential(nn.Linear(in_features, hidden_features), first_nl))

        for i in range(num_hidden_layers):
            self.net.append(nn.Sequential(nn.Linear(hidden_features, hidden_features), nl))

        if outermost_linear:
            self.net.append(nn.Sequential(nn.Linear(hidden_features, out_features), ))
        else:
            self.net.append(nn.Sequential(nn.Linear(hidden_features, out_features), nl))

        self.net = nn.Sequential(*self.net)
        if self.weight_init is not None:
            self.net.apply(self.weight_init)

        if self.first_layer_init is not None:
            self.net[0].apply(self.first_layer_init)

    def forward(self, x):
        output = self.net(x)
        return output

class HashGridNeRF(nn.Module):
    def __init__(self, hash_param, dtype=None) -> None:
    # def __init__(self, hash_n_levels, hash_n_features_per_level, hash_log2_hashmap_size, hash_base_resolution,
    # nerf_hid_dim, nerf_hid_layer_num, hetero_latent_dim=0, dtype=None) -> None:
        super().__init__()

        # self.hash_grid_config = {
        #     "otype": "HashGrid",
        #     "n_levels": 16,
        #     "n_features_per_level": 2,
        #     "log2_hashmap_size": 19,
        #     "base_resolution": 16,
        #     "per_level_scale": 1.4472692012786865,
        # }
        per_level_scale =  torch.exp((torch.log(torch.tensor(hash_param["hash_finest_resolution"]))-\
            torch.log(torch.tensor(hash_param["hash_base_resolution"])))/(torch.tensor(hash_param["hash_n_levels"])-1))
        # print('per_level_scale is', per_level_scale)
        # print('per_level_scale is', type(per_level_scale))
        # print('per_level_scale is', type(per_level_scale.item()))
        # print('per_level_scale is', type(np.array(per_level_scale)))
        # print(type(1.4472692012786865))
        self.hash_grid_config = {
            "otype": "HashGrid",
            "n_levels": hash_param["hash_n_levels"],#16 哈希网格的层级数（多分辨率数量）:每一层级对应不同的空间分辨率（从粗到细），通过多尺度编码捕捉不同频段的细节
            "n_features_per_level": hash_param["hash_n_features_per_level"],#n_features_per_level must be 1, 2, 4, or 8. 每层哈希网格的特征维度数:每个网格点存储的特征向量的长度
            "log2_hashmap_size": hash_param["hash_log2_hashmap_size"],#19 哈希表大小的对数: 控制哈希表的容量，避免哈希冲突。较大的值能减少冲突但增加内存。
            "base_resolution": hash_param["hash_base_resolution"],#16 最粗层级的网格分辨率（边长）: 决定最底层网格的稀疏程度。
            "per_level_scale": per_level_scale.item(), #决定最底层网格的稀疏程度。:控制分辨率增长的速率
            # "per_level_scale": 1.4472692012786865,
        }

        self.dtype = dtype
        self.hash_grid_encoding = tcnn.Encoding(3, self.hash_grid_config, dtype=dtype, seed=random.randint(0, 1524367))
        # self.mlp = tcnn.Network(self.hash_grid_encoding.n_output_dims + hetero_latent_dim, 1, self.mlp_config, seed=random.randint(0, 1524367))

    def forward(self, coords):#, latent_variable=None):
        # print(len(coords.shape))
        encoded_pos = self.hash_grid_encoding(coords.reshape(-1, 3))
        # if len(coords.shape) == 3:
        #     B, N, _ = coords.shape
        #     encoded_pos = torch.concat([torch.sin(encoded_pos), torch.cos(encoded_pos), coords.reshape(-1, 3)], -1).reshape(B, N, -1)
        # elif len(coords.shape) == 2:
        #     encoded_pos = torch.concat([torch.sin(encoded_pos), torch.cos(encoded_pos), coords.reshape(-1, 3)], -1)
        return encoded_pos

class PositionalDecoder(nn.Module):
    def __init__(
        self,
        in_dim,
        D,
        nlayers,
        hidden_dim,
        activation,
        dec_type='mlp',
        enc_type="geom_ft",
        enc_dim=None,
        feat_sigma=.5,
        bias=True,
        base_radius = None,
        pos_embed = 0,
        scale_correction = 0,
        w0: Optional[float] = None,
        hash_param: Optional[Dict[str, int]] = None,
        grid_config: Optional[Dict[str, int]] = None,
    ):
        super(PositionalDecoder, self).__init__()
        assert in_dim >= 3
        self.zdim = in_dim - 3
        self.D = D
        self.D2 = D // 2
        self.DD = 2 * (D // 2)
        self.enc_dim = self.D2  if enc_dim is None else enc_dim
        self.enc_type = enc_type
        # self.in_dim = self.enc_dim *6 + self.zdim
        self.dec_type=dec_type
        self.base_radius = base_radius
        self.scale_correction = False
        self.pos_est = False
        self.rand_freqs = None
        self.hash_param = hash_param
        self.grid_config = grid_config
        self.hard_concat = grid_config['hard_concat']
        # self.grids, self.feature_dim = self.get_grids(self.grid_config)

        if enc_type == "hash":
            if self.hard_concat:
                self.in_dim = self.hash_param['hash_n_levels'] * self.hash_param['hash_n_features_per_level'] + self.zdim + self.enc_dim * 3 * 2
                # self.in_dim = 3 + 2 * self.hash_param['hash_n_levels'] * self.hash_param['hash_n_features_per_level'] + self.zdim + self.enc_dim * 3 * 2
            else: 
                self.in_dim = self.hash_param['hash_n_levels'] * self.hash_param['hash_n_features_per_level'] + self.zdim
                # self.in_dim = 3 + 2 * self.hash_param['hash_n_levels'] * self.hash_param['hash_n_features_per_level'] + self.zdim
        # elif enc_type == "hash_geom_ft":
        #     self.in_dim = 3 * 2 * self.hash_param['hash_n_levels'] * self.hash_param['hash_n_features_per_level'] + self.zdim
        # elif enc_type == "hash_encode_geom_ft":
        #     self.in_dim = self.enc_dim * 2 * self.hash_param['hash_n_levels'] * self.hash_param['hash_n_features_per_level'] + self.zdim
        # elif enc_type == "hash_combine_geom_ft":
        #     self.in_dim = self.enc_dim * 2 * (3+self.hash_param['hash_n_levels'] * self.hash_param['hash_n_features_per_level']) + self.zdim
        elif enc_type == "triplane_ver1" or enc_type == "triplane_ver3":
            self.grids, self.feature_dim = self.get_grids(self.grid_config)
            if self.hard_concat:
                self.in_dim = self.grid_config['output_dim'] + self.zdim + self.enc_dim * 3 * 2
            else:
                self.in_dim = self.grid_config['output_dim'] + self.zdim
        # elif enc_type == "hash_weight":
        #     self.in_dim = 2 * self.hash_param['hash_n_levels'] * self.hash_param['hash_n_features_per_level'] + self.zdim
        elif enc_type == "none":
            self.in_dim = 3 + self.zdim
        elif enc_type =="pet_ver1" or enc_type =="pet_ver2":
            self.grids, self.feature_dim = self.get_grids(self.grid_config)
            # self.in_dim = 3 * self.grid_config['output_dim'] + self.zdim
            if self.hard_concat:
                self.in_dim = 3*self.grid_config['output_dim'] + self.zdim + self.enc_dim * 3 * 2
            else:
                self.in_dim = 3*self.grid_config['output_dim'] + self.zdim
        elif enc_type =="pet_ver3":
            self.grids, self.feature_dim = self.get_grids(self.grid_config)
            if self.hard_concat:
                self.in_dim = 3*self.grid_config['output_dim'] + self.zdim + self.enc_dim * 3 * 2
            else:
                self.in_dim = 3*self.grid_config['output_dim'] + self.zdim
        elif enc_type =="pet_ver4":
            self.grids, self.feature_dim = self.get_grids(self.grid_config)
            # self.enc_dim = max(enc_dim, int(self.grid_config['output_dim']/2))
            self.enc_dim = int(self.grid_config['output_dim']/2)
            if self.hard_concat:
                self.in_dim = 4*self.grid_config['output_dim'] + self.zdim + self.enc_dim * 3 * 2
            else:
                self.in_dim = 4*self.grid_config['output_dim'] + self.zdim
        elif enc_type =="pet_ver5":
            self.grids, self.feature_dim = self.get_grids(self.grid_config)
            self.enc_dim = max(enc_dim, int(self.grid_config['output_dim']/2))
            self.enc_dim = int(self.grid_config['output_dim']/2)
            if self.hard_concat:
                self.in_dim = 4*self.grid_config['output_dim'] + self.zdim + self.enc_dim * 3 * 2
            else:
                self.in_dim = 4*self.grid_config['output_dim'] + self.zdim
        elif enc_type == "dvgo_v1":
            if self.hard_concat:
                self.in_dim = self.enc_dim *6 + self.zdim + self.grid_config['output_dim']
            else:
                self.in_dim = self.grid_config['output_dim'] + self.zdim
        elif enc_type == "freenerf":
            self.in_dim = self.enc_dim *6 + self.zdim + 3
        else:
            self.in_dim = self.enc_dim *6 + self.zdim
        
        # if enc_type == "triplane_ver5" or enc_type == "triplane_ver6" or enc_type == "triplane_ver7" or enc_type == "triplane_ver8" or enc_type == "triplane_ver10" or enc_type == "triplane_ver11" or enc_type == "triplane_ver12":
        #     self.tri_para = TriPlaneGenerator(3, self.grid_config['nlayers'], hidden_dim, self.grid_config['output_dim'], activation=nn.Softplus)
        #     # print(self.sdf_para)
        #     # sys.exit()
        # if enc_type == "triplane_ver9":
        #     self.tri_para = TriPlaneGeneratorv2(3, self.grid_config['nlayers'], hidden_dim, self.grid_config['output_dim'], activation=nn.Softplus)

        if pos_embed>0:
            self.rot_embed = nn.Embedding(pos_embed, 6)
            self.trans_embed = nn.Embedding(pos_embed, 2)
            # nn.init.uniform_(self.trans_embed.weight, a=-0.0001, b=0.0001)
            self.trans_embed.weight.data.zero_()
            self.pos_est = True
        if scale_correction > 0:
            self.scale = nn.Embedding(scale_correction, 1)
            nn.init.zeros_(self.scale.weight)
            self.background = nn.Embedding(scale_correction, 1)
            nn.init.zeros_(self.background.weight)
            self.scale_correction = True

        if enc_type == "gaussian" or enc_type == "gaussian_geom_ft":
            # We construct 3 * self.enc_dim random vector frequences, to match the original positional encoding:
            # In the positional encoding we produce self.enc_dim features for each of the x,y,z dimensions,
            # whereas in gaussian encoding we produce self.enc_dim features each with random x,y,z components
            #
            # Each of the random feats is the sine/cosine of the dot product of the coordinates with a frequency
            # vector sampled from a gaussian with std of feat_sigma

            rand_freqs = (
                torch.randn((3 * self.enc_dim, 3), dtype=torch.float) * feat_sigma
            )
            # rand_freqs = torch.Tensor(truncnorm.rvs(-np.pi*2/feat_sigma, np.pi*2/feat_sigma, scale = feat_sigma * self.D2, size = (3 * self.enc_dim, 3)))
            # make rand_feats a parameter so it is saved in the checkpoint, but do not perform SGD on it
            self.rand_freqs = nn.Parameter(rand_freqs, requires_grad=False) 
            self.feat_sigma = feat_sigma
        elif enc_type == "hash" or enc_type == "hash_geom_ft" or enc_type == "hash_weight" or enc_type == "hash_encode_geom_ft" or enc_type == "hash_combine_geom_ft":
            self.pe = HashGridNeRF(self.hash_param)
        elif enc_type == "dvgo":
            self.grids = self.get_densegrid()
        elif enc_type == "dvgo_v1":
            self.grids = self.get_densegrid_encode(self.grid_config['output_dim'],a=grid_config["range"][0], b=grid_config["range"][-1])
        else:
            self.rand_feats = None

        if dec_type == 'mlp':
            self.decoder = MLP(self.in_dim, nlayers, hidden_dim, 1, activation, bias=bias)
        elif dec_type == 'resid':
            self.decoder = ResidLinearMLP(self.in_dim, nlayers, hidden_dim, 1, activation, bias=bias)
        elif dec_type == 'siren':
            # in_features, out_features, num_hidden_layers, hidden_features, outermost_linear=True, w0=1
            self.decoder = SIREN(self.in_dim, 1, nlayers, hidden_dim, w0=w0)
    
    def get_trigrid(self, a=0.1, b=0.5):
        grid_coefs = nn.ParameterList()
        
        for i in range(3):
            new_grid_coef = nn.Parameter(torch.empty(
                [1, self.grid_config['output_dim'], self.DD, self.DD]))
            nn.init.uniform_(new_grid_coef, a=a, b=b)
            grid_coefs.append(new_grid_coef)
            
        return grid_coefs
    
    def get_densegrid(self):
        grid = nn.Parameter(torch.zeros([1, 1 , self.DD, self.DD, self.DD]))   
        return grid
    
    def get_densegrid_encode(self, out_dim, a, b):
        grid = nn.ParameterList()
        init_grid = nn.Parameter(torch.zeros([1, out_dim , self.DD, self.DD, self.DD]))   
        nn.init.uniform_(init_grid, a=a, b=b)
        grid.append(init_grid)
        return grid
    
    def get_trigrid_new(self, a=0.1, b=0.5):
        grid_coef = nn.Parameter(torch.empty(
                [3,  self.grid_config['output_dim'], self.DD, self.DD]))
        nn.init.uniform_(grid_coef, a=a, b=b)
        return grid_coef
    
    def get_embeddings(self):
        embeddings = nn.Parameter(
            torch.randn(
                (3, self.grid_config['output_dim'], self.DD, self.DD),
                dtype=torch.float32,
            ) * 1 / math.sqrt(self.grid_config['output_dim']))
            
        return embeddings

    def get_triplane(self):
        ini_tri = torch.randn([3, self.grid_config['output_dim'], self.DD, self.DD])
        xs = (torch.arange(self.DD) - (self.DD / 2 - 0.5)) / (self.DD / 2 - 0.5)
        ys = (torch.arange(self.DD) - (self.DD / 2 - 0.5)) / (self.DD / 2 - 0.5)
        zs = torch.zeros(self.DD, self.DD)
        (xs, ys) = torch.meshgrid(xs, ys, indexing='ij')
        # (ys, xs) = torch.meshgrid(ys, xs)
        inputx = torch.stack([zs, xs, ys]).permute(1, 2, 0).reshape(self.DD ** 2, 3)
        inputy = torch.stack([xs, zs, ys]).permute(1, 2, 0).reshape(self.DD ** 2, 3)
        inputz = torch.stack([xs, ys, zs]).permute(1, 2, 0).reshape(self.DD ** 2, 3)
        # print(inputx.shape, self.tri_para(inputx).shape)
        # print(self.tri_para(inputx).permute(1, 0).reshape(self.grid_config['output_dim'], self.DD, self.DD).shape)
        # sys.exit()
        ini_tri[0] = self.tri_para(inputx).permute(1, 0).reshape(self.grid_config['output_dim'], self.DD, self.DD)
        ini_tri[1] = self.tri_para(inputy).permute(1, 0).reshape(self.grid_config['output_dim'], self.DD, self.DD)
        ini_tri[2] = self.tri_para(inputz).permute(1, 0).reshape(self.grid_config['output_dim'], self.DD, self.DD)
        return ini_tri

    def get_grids(self, grid_config):
        # grids = nn.ModuleList()
        feature_dim = 0
        # print(grid_config['grid_size'])
        if grid_config['grid_size'] is None:
            grid_resolution = [self.D, self.D, self.D]
        else:
            grid_resolution = [grid_config['grid_size'], grid_config['grid_size'], grid_config['grid_size']]
        # print(grid_config["input_coordinate_dim"],grid_config["input_coordinate_dim"],grid_config["grid_dimensions"])
        grids = self.init_grid_param(
                grid_nd=2,
                in_dim=3,
                out_dim=grid_config["output_dim"],
                reso=grid_resolution,
                adaptive_range=grid_config["range"],)
        feature_dim += grids[-1].shape[1]
        # print('grids is', grids)
        # print(feature_dim)
        # sys.exit()
        return grids, feature_dim

    def init_grid_param(self,
        grid_nd: int,
        in_dim: int,
        out_dim: int,
        reso: Sequence[int],
        adaptive_range = [0.1, 0.5]):
        # a: float = 0.1,
        # b: float = 0.5):

        coo_combs = list(itertools.combinations(range(in_dim), grid_nd))
        grid_coefs = nn.ParameterList()
        
        for ci, coo_comb in enumerate(coo_combs):
            # print(torch.empty(
            #     [1, out_dim] + [reso[cc] for cc in coo_comb[::-1]]).shape)
            # torch.Size([1, 32, 256, 256])
            new_grid_coef = nn.Parameter(torch.empty(
                [1, out_dim] + [reso[cc] for cc in coo_comb[::-1]]))
            nn.init.uniform_(new_grid_coef, a=adaptive_range[0], b=adaptive_range[1])
            # nn.init.uniform_(new_grid_coef, a=a, b=b)
            grid_coefs.append(new_grid_coef)
            
        return grid_coefs

    def interpolate_ms_features(self, pts: torch.Tensor,
                                grids: Collection[Iterable[nn.Module]],
                                grid_dimensions: int,
                                concat_features: bool,
                                num_levels: Optional[int],
                                ):
        coo_combs = list(itertools.combinations(
            range(pts.shape[-1]), grid_dimensions)
        )#Y, X, Z
        # print(coo_combs)#[(0, 1), (0, 2), (1, 2)]
        # print(grid_dimensions)
        n = pts.shape[0]
        # print(concat_features)
        # sys.exit()
        if concat_features:
            interp_space = []
        else:
            interp_space = 1
        for ci, coo_comb in enumerate(coo_combs):
            feature_dim = grids[ci].shape[1]  # shape of grid[ci]: 1, out_dim, *reso
            # print(grids[ci].shape, pts[..., coo_comb].unsqueeze(0).unsqueeze(0).shape)
            interp_out_plane = F.grid_sample(
                grids[ci],  # [B, feature_dim, reso, ...]
                pts[..., coo_comb].unsqueeze(0).unsqueeze(0),  # [B, 1, ..., n, grid_dim]
                align_corners=True,
                mode='bilinear', padding_mode='border').view(feature_dim, n).transpose(-1, -2)
            if concat_features:
                interp_space.append(interp_out_plane)
            else:
                interp_space *= interp_out_plane
        if concat_features:
            # return torch.concat(interp_space, -1)
            return interp_space
        else:
            return interp_space

    def project_onto_planes(self, coordinates):
        planes = self.plane_axes.to(coordinates.device)
        # 将三维空间中的点（coordinates）投影到一组平面（planes）上，并返回每个点在对应平面上的二维投影坐标
        N, M, C = coordinates.shape #1, 131072, 3
        # print('coordinates, planes is', coordinates.shape, planes.shape)
        # print(coordinates[:,0,:])
        # 给定的 planes 定义了三个正交平面，分别对应 标准 XY 平面 和两个 坐标轴置换后的平面（YZ 和 ZX）
        n_planes, _, _ = planes.shape
        # print('planes is', planes.shape)
        # print('coordinates is', coordinates.shape)#torch.Size([1, 131072, 3])
        coordinates = coordinates.unsqueeze(1).expand(-1, n_planes, -1, -1).reshape(N*n_planes, M, 3)
        # print('coordinates is', coordinates.shape)#coordinates is torch.Size([3, 131072, 3])
        # 计算平面的逆矩阵，逆矩阵用于将点坐标转换到平面定义的局部坐标系。
        inv_planes = torch.linalg.inv(planes).unsqueeze(0).expand(N, -1, -1, -1).reshape(N*n_planes, 3, 3)
        # 投影计算
        # print('coordinates, inv_planes is', coordinates.shape, inv_planes.shape)
        # print(coordinates.device, inv_planes.device)
        projections = torch.bmm(coordinates, inv_planes)
        #对每个点，通过矩阵乘法（torch.bmm）将其坐标与对应平面的逆矩阵相乘，得到投影后的三维坐标（局部坐标系）。
        #仅保留投影后的前两个维度（即平面上的二维坐标），舍弃垂直于平面的第三个维度。
        # print('coordinates, projections is', coordinates.shape, projections.shape)
        # print(coordinates[:,0,:])
        # print(projections[:,0,:])#xyz,yzx,zxy
        # #yzx,zxy,xyz
        # print(coordinates.dtype,inv_planes.dtype, projections.dtype)
        # sys.exit()
        return projections[..., :2]

    def positional_encoding_geom(self, coords):
        """Expand coordinates in the Fourier basis with geometrically spaced wavelengths from 2/D to 2pi"""
        freqs = torch.arange(self.enc_dim, dtype=torch.float, device=coords.device)
        # print('self.enc_type is', self.enc_type)
        if self.enc_type == "geom_ft":
            freqs = (
                self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1))
            )  # option 1: 2/D to 1
        elif self.enc_type == "geom_full":
            freqs = (
                self.DD
                * np.pi
                * (1.0 / self.DD / np.pi) ** (freqs / (self.enc_dim - 1))
            )  # option 2: 2/D to 2pi
        elif self.enc_type == "geom_real":
            freqs = (
                2
                * np.pi
                * (self.DD / 2) ** (freqs / (self.enc_dim - 1))
            )  # option 2: 2/D to 2pi
        elif self.enc_type == "geom_lowf":
            freqs = self.D2 * (1.0 / self.D2) ** (
                freqs / (self.enc_dim - 1)
            )  # option 3: 2/D*2pi to 2pi
        elif self.enc_type == "geom_nohighf":
            freqs = self.D2 * (2.0 * np.pi / self.D2) ** (
                freqs / (self.enc_dim - 1)
            )  # option 4: 2/D*2pi to 1
        elif self.enc_type == "linear_lowf":
            return self.positional_encoding_linear(coords)
        elif (self.enc_type == "gaussian") or (self.enc_type == "log_uniform"):
            return self.random_fourier_encoding(coords)
        elif self.enc_type == "dvgo":
            x = F.grid_sample(
                self.grids,  # [B, feature_dim, reso, ...]
                2*coords.unsqueeze(0).unsqueeze(0).unsqueeze(0),  # [B, 1, ..., n, grid_dim]
                align_corners=True,
                mode='bilinear', padding_mode='border')
            # print(x.shape)
            # sys.exit()
            return x
        elif self.enc_type == "dvgo_v1":
            encoded_pos = F.grid_sample(
                self.grids,  # [B, feature_dim, reso, ...]
                coords.unsqueeze(0).unsqueeze(0).unsqueeze(0),  # [B, 1, ..., n, grid_dim]
                align_corners=True,
                mode='bilinear', padding_mode='border').squeeze().transpose(-1, -2)
            # print(encoded_pos.shape)
            if self.hard_concat:
                freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
                freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
                coords = coords.unsqueeze(-1)
                x = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
                x = x.reshape(*coords.shape[:-2], -1)
                # print(x.shape, encoded_pos.shape)
                x = torch.cat([x, encoded_pos], -1)
                x = x.view(*coords.shape[:-2], self.in_dim - self.zdim)
            else:
                x = encoded_pos.view(*coords.shape[:-1], self.in_dim - self.zdim)
            # print(x.shape)
            # sys.exit()
            return x
        elif self.enc_type == "freenerf":

            freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
            freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
            coords = coords.unsqueeze(-1)
            # print(coords.shape)
            x = torch.cat([coords, torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
            # print(x.shape)
            x = x.reshape(*coords.shape[:-2], -1)
            x = x.view(*coords.shape[:-2], self.in_dim - self.zdim)
            # sys.exit()
            return x
        elif self.enc_type == "plus2":

            freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
            freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
            coords = coords.unsqueeze(-1)*2
            # print(coords.shape)
            x = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
            # print(x.shape)
            x = x.reshape(*coords.shape[:-2], -1)
            # print(x.shape)
            x = x.view(*coords.shape[:-2], self.in_dim - self.zdim)
            # sys.exit()
            return x
        elif self.enc_type == "hash":
            encoded_pos = self.pe(coords)
            # print(encoded_pos.shape)
            # encoded_pos = torch.concat([torch.sin(encoded_pos), torch.cos(encoded_pos), coords.reshape(-1, 3)], -1)

            if self.hard_concat:
                freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
                freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
                coords = coords.unsqueeze(-1)
                x = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
                x = x.reshape(*coords.shape[:-2], -1)
                x = torch.cat([x, encoded_pos], -1)
                x = x.view(*coords.shape[:-2], self.in_dim - self.zdim)
            else:
                # encoded_pos = torch.concat([encoded_pos, coords.reshape(-1, 3)], -1)
                # x = encoded_pos.view(*coords.shape[:1], -1)
                # print(coords.shape)
                # print(coords.shape[:-1])
                # print(encoded_pos.shape)
                # print(self.in_dim - self.zdim)
                x = encoded_pos.view(*coords.shape[:-1], self.in_dim - self.zdim)

            # print(x.shape)
            # sys.exit()
            return x
        elif self.enc_type == "triplane_ver1":
            features_coords = self.interpolate_ms_features(
                coords.reshape(-1, 3), grids=self.grids,  # noqa
                grid_dimensions=2,
                concat_features=False, num_levels=None)
            if self.hard_concat:
                freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
                freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
                coords = coords.unsqueeze(-1)
                x = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
                x = x.reshape(*coords.shape[:-2], -1)
                x = torch.cat([x, features_coords], -1)
                x = x.view(*coords.shape[:-2], self.in_dim - self.zdim)
            else:
                x = features_coords
                x = x.view(*coords.shape[:-1], self.in_dim - self.zdim)
            return x
        
        elif self.enc_type == "pet_ver1":
            #[(0, 1), (0, 2), (1, 2)]
            features_coords = self.interpolate_ms_features(
                coords.reshape(-1, 3)*2, grids=self.grids,  # noqa
                grid_dimensions=2,
                concat_features=True, num_levels=None)
            # print(len(features_coords),features_coords[0].shape)
            # sys.exit()
            adaptive_feature = []
            # if self.hard_concat:
            freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
            freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
            coords = coords.unsqueeze(-1)
            pe = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
            for num in range(pe.size(1)):
                # print(features_coords[num].shape)
                # print(pe[:,3 - num -1,:].shape)
                weight = features_coords[num]
                x = pe[:,3 - num -1,:]
                if self.grid_config['output_dim'] < 2*self.enc_dim:
                    # x = weight*x[:, ::int(2*self.enc_dim/self.grid_config['output_dim'])]  
                    # 切片操作
                    adaptive_feature.append(weight*x[:, ::int(2*self.enc_dim/self.grid_config['output_dim'])])
                    # print(x.shape)
                elif self.grid_config['output_dim'] > 2*self.enc_dim:
                    adaptive_feature.append(weight*x.tile(1,1,self.grid_config['output_dim']/(2*self.enc_dim)))
                else:
                    adaptive_feature.append(weight*x)
            adaptive_feature = torch.cat(adaptive_feature, -1)
            # print(adaptive_feature.shape)
            if self.hard_concat:
                x = torch.cat([pe.reshape(*coords.shape[:-2], -1), adaptive_feature], -1)
            else:
                x = adaptive_feature
            return x
        elif self.enc_type == "pet_ver2":
            #[(0, 1), (0, 2), (1, 2)]
            features_coords = self.interpolate_ms_features(
                coords.reshape(-1, 3)*2, grids=self.grids,  # noqa
                grid_dimensions=2,
                concat_features=True, num_levels=None)
            # print(len(features_coords),features_coords[0].shape)
            # sys.exit()
            features_coords = torch.cat(features_coords, -1)
            freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
            freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
            coords = coords.unsqueeze(-1)
            pe = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1) # B x 35 x D
            # print(pe.shape)
            if self.grid_config['output_dim'] < 2*self.enc_dim:
                adaptive_feature = features_coords * pe.flip(1) [:, :, ::int(2*self.enc_dim/self.grid_config['output_dim'])].reshape(*coords.shape[:-2], -1)
            elif self.grid_config['output_dim'] > 2*self.enc_dim:
                adaptive_feature = features_coords * pe.flip(1) .tile(1, 1, int(self.grid_config['output_dim']/(2*self.enc_dim))).reshape(*coords.shape[:-2], -1)
            else:
                adaptive_feature = features_coords * pe.flip(1) .reshape(*coords.shape[:-2], -1)
            if self.hard_concat:
                x = torch.cat([pe.reshape(*coords.shape[:-2], -1), adaptive_feature], -1)
            else:
                x = adaptive_feature
            return x
        
        elif self.enc_type == "pet_ver4":
            #[(0, 1), (0, 2), (1, 2)]
            features_coords_list = self.interpolate_ms_features(
                coords.reshape(-1, 3)*2, grids=self.grids,  # noqa
                grid_dimensions=2,
                concat_features=True, num_levels=None)
            # print(len(features_coords),features_coords[0].shape)
            # sys.exit()
            features_coords = torch.cat(features_coords_list, -1)
            features = math.prod(features_coords_list)
            freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
            # freqs = (
            #     2
            #     * np.pi
            #     * (self.DD / 2) ** (freqs / (self.enc_dim - 1))
            # )  # option 2: 2/D to 2pi
            freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
            coords = coords.unsqueeze(-1)
            pe = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
            # print(pe.shape)
            # if self.grid_config['output_dim'] < 2*self.enc_dim:
            #     adaptive_feature = features_coords * pe[:, :, ::int(2*self.enc_dim/self.grid_config['output_dim'])].reshape(*coords.shape[:-2], -1)
            # elif self.grid_config['output_dim'] > 2*self.enc_dim:
            #     adaptive_feature = features_coords * pe.tile(1, 1, int(self.grid_config['output_dim']/(2*self.enc_dim))).reshape(*coords.shape[:-2], -1)
            # else:
            adaptive_feature = features_coords * pe.flip(1).reshape(*coords.shape[:-2], -1)
            # print(adaptive_feature.shape, pe.shape, features_coords.shape, features.shape)
            if self.hard_concat:
                x = torch.cat([pe.reshape(*coords.shape[:-2], -1), features, adaptive_feature], -1)
            else:
                x = torch.cat([features, adaptive_feature], -1)
            # print(self.in_dim)
            # print(x.shape)
            # sys.exit()
            return x
        elif self.enc_type == "pet_ver5":
            #[(0, 1), (0, 2), (1, 2)]
            features_coords_list = self.interpolate_ms_features(
                coords.reshape(-1, 3), grids=self.grids,  # noqa
                grid_dimensions=2,
                concat_features=True, num_levels=None)
            # print(len(features_coords),features_coords[0].shape)
            # sys.exit()
            features_coords = torch.cat(features_coords_list, -1)
            features = math.prod(features_coords_list)
            freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
            # freqs = (
            #     2
            #     * np.pi
            #     * (self.DD / 2) ** (freqs / (self.enc_dim - 1))
            # )  # option 2: 2/D to 2pi
            freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
            coords = coords.unsqueeze(-1)
            pe = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
            # print(pe.shape)
            if self.grid_config['output_dim'] < 2*self.enc_dim:
                adaptive_feature = features_coords * pe.flip(1)[:, :, ::int(2*self.enc_dim/self.grid_config['output_dim'])].reshape(*coords.shape[:-2], -1)
            # elif self.grid_config['output_dim'] > 2*self.enc_dim:
            #     adaptive_feature = features_coords * pe.tile(1, 1, int(self.grid_config['output_dim']/(2*self.enc_dim))).reshape(*coords.shape[:-2], -1)
            else:
                adaptive_feature = features_coords * pe.flip(1).reshape(*coords.shape[:-2], -1)
            # print(adaptive_feature.shape, pe.shape, features_coords.shape, features.shape)
            if self.hard_concat:
                x = torch.cat([pe.reshape(*coords.shape[:-2], -1), features, adaptive_feature], -1)
            else:
                x = torch.cat([features, adaptive_feature], -1)
            # print(self.in_dim)
            # print(x.shape)
            # sys.exit()
            return x
        elif self.enc_type == "pet_ver3":
            #[(0, 1), (0, 2), (1, 2)]
            features_coords = self.interpolate_ms_features(
                coords.reshape(-1, 3)*2, grids=self.grids,  # noqa
                grid_dimensions=2,
                concat_features=True, num_levels=None)
            # print(len(features_coords),features_coords[0].shape)
            # sys.exit()
            features_coords = torch.cat(features_coords, -1)
            freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
            freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
            coords = coords.unsqueeze(-1)
            x = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
            pe = x.flip(1)
            # print(pe.shape)
            if self.grid_config['output_dim'] < 2*self.enc_dim:
                adaptive_feature = features_coords * pe[:, :, ::int(2*self.enc_dim/self.grid_config['output_dim'])].reshape(*coords.shape[:-2], -1)
            elif self.grid_config['output_dim'] > 2*self.enc_dim:
                adaptive_feature = features_coords * pe.tile(1, 1, int(self.grid_config['output_dim']/(2*self.enc_dim))).reshape(*coords.shape[:-2], -1)
            else:
                adaptive_feature = features_coords * pe.reshape(*coords.shape[:-2], -1)
            if self.hard_concat:
                x = x.reshape(*coords.shape[:-2], -1)
                x = torch.cat([x, adaptive_feature], -1)
                x = x.view(*coords.shape[:-2], self.in_dim - self.zdim)
            else:
                x = adaptive_feature.view(*coords.shape[:-2], self.in_dim - self.zdim)
            return x
        elif self.enc_type == "triplane_ver3":
            features_coords = self.interpolate_ms_features(
                coords.reshape(-1, 3)*2, grids=self.grids,  # noqa
                grid_dimensions=2,
                concat_features=False, num_levels=None)
            if self.hard_concat:
                freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
                freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
                coords = coords.unsqueeze(-1)
                x = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
                x = x.reshape(*coords.shape[:-2], -1)
                x = torch.cat([x, features_coords], -1)
                x = x.view(*coords.shape[:-2], self.in_dim - self.zdim)
            else:
                x = features_coords
                x = x.view(*coords.shape[:-1], self.in_dim - self.zdim)
            return x
        elif self.enc_type == "triplane_ver2":
            features_coords = self.interpolate_ms_features(
                coords.reshape(-1, 3), grids=self.grids,  # noqa
                grid_dimensions=2,
                concat_features=False, num_levels=None)
            if self.hard_concat:
                freqs = (self.DD * np.pi * (2.0 / self.DD) ** (freqs / (self.enc_dim - 1)))
                freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
                coords = coords.unsqueeze(-1)
                print(torch.sin(coords * freqs).shape)
                a = torch.sin(coords * freqs)
                print('a',a[:1])
                b = torch.cos(coords * freqs)
                print('b',b[:1])
                x = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 35 x D
                print('x', x[:2])
                sys.exit()
                x = x.reshape(*coords.shape[:-2], -1)
                x = torch.cat([x, features_coords], -1)
                x = x.view(*coords.shape[:-2], self.in_dim - self.zdim)
            else:
                x = features_coords
                x = x.view(*coords.shape[:-1], self.in_dim - self.zdim)
            return x
        
        elif self.enc_type == "none":
            return coords.reshape(-1, 3)
        else:
            raise RuntimeError("Encoding type {} not recognized".format(self.enc_type))
        freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
        coords = coords.unsqueeze(-1)  # B x 3 x 1
        x = torch.cat([torch.sin(coords * freqs), torch.cos(coords * freqs)], -1)  # B x 3 x D
        x = x.view(*coords.shape[:-2], self.in_dim - self.zdim)  # B x in_dim-zdim
        return x

    def positional_encoding_linear(self, coords):
        """Expand coordinates in the Fourier basis, i.e. cos(k*n/N), sin(k*n/N), n=0,...,N//2"""
        freqs = torch.arange(1, self.D2 + 1, dtype=torch.float, device=coords.device)
        freqs = freqs.view(*[1] * len(coords.shape), -1)  # 1 x 1 x D2
        coords = coords.unsqueeze(-1)  # B x 3 x 1
        k = coords[..., 0:3, :] * freqs  # B x 3 x D2
        s = torch.sin(k)  # B x 3 x D2
        c = torch.cos(k)  # B x 3 x D2
        x = torch.cat([s, c], -1)  # B x 3 x D
        x = x.view(*coords.shape[:-2], self.in_dim - self.zdim)  # B x in_dim-zdim
        if self.zdim > 0:
            x = torch.cat([x, coords[..., 3:, :].squeeze(-1)], -1)
            assert x.shape[-1] == self.in_dim
        return x

    def random_fourier_encoding(self, coords):
        assert self.rand_freqs is not None
        # k = coords . rand_freqs
        # expand rand_freqs with singleton dimension along the batch dimensions
        # e.g. dim (1, ..., 1, n_rand_feats, 3)
        freqs = self.rand_freqs.view(*[1] * (len(coords.shape) - 1), -1, 3) * self.D2

        k = (coords[..., None, :] * freqs).sum(-1)  # compute k
        s = torch.sin(k) 
        c = torch.cos(k) 
        x = torch.cat([s, c], -1)
        x = x.view(*coords.shape[:-1], self.in_dim - self.zdim)
        if self.zdim > 0:
            x = torch.cat([x, coords[..., 3:]], -1)
            assert x.shape[-1] == self.in_dim
        return x
    
    def reinitialize(self):
        if self.rand_freqs is not None:
            if self.symmetry is not None:
                rand_freqs = []
                rand_freqs_tmp = torch.randn((3 * self.enc_dim // len(self.symmetry), 3), dtype=torch.float) * self.feat_sigma
                for i in range(len(self.symmetry)):
                    rand_freqs.append(rand_freqs_tmp @ self.symmetry[i].permute([1, 0]))
                rand_freqs = torch.cat(rand_freqs)
            else:
                rand_freqs = (
                    torch.randn((3 * self.enc_dim, 3), dtype=torch.float) * self.feat_sigma
                )
            # make rand_feats a parameter so it is saved in the checkpoint, but do not perform SGD on it
            self.rand_freqs.data = rand_freqs.to(self.rand_freqs.device)
        for layer in self.decoder.main:
            if isinstance(layer, MyLinear):
                layer.reset_parameters()


    def forward(self, coords, mask=None, ctf=None, t=None, T=None):
        """Input should be coordinates from [-.5,.5]"""
        # assert (coords[..., 0:3].abs() - 0.5 < 1e-4).all()
        B = coords.shape[0]
        D = self.D
        coords = coords[mask>0]

        #Valid Grid
        valid_grid_num = coords.size(0)
        if self.zdim > 0:
            output = self.decoder(torch.cat([self.positional_encoding_geom(coords[..., :3]), coords[..., 3:]], -1))
        else:
            if self.enc_type== 'freenerf':
                pe = self.positional_encoding_geom(coords)
                if t == None:
                    output = self.decoder(pe)
                else:
                    # print(pe.shape)
                    frequency_mask = torch.zeros(pe.size(-1)).to(coords.device)
                    frequency_mask[:3+int(t*self.in_dim/T)] = 1
                    frequency_mask[3+int(t*self.in_dim/T):6+int(t*self.in_dim/T)] = t / T - math.floor(t / T)
                    frequency_mask[6+int(t*self.in_dim/T):] = 0
                    output = self.decoder(pe*frequency_mask.repeat(valid_grid_num, 1))
                # sys.exit()
            elif self.enc_type== 'dvgo':
                output = self.positional_encoding_geom(coords).squeeze()
                # print(output.shape)
                # print(mask.shape)
                # output = torch.zeros([B,D**3],device=coords.device, dtype=output.dtype).masked_scatter(mask>0, output).view(B,D,D,D)
                # print(output.shape)
                # sys.exit()
            else:
                output = self.decoder(self.positional_encoding_geom(coords))
        
        output = torch.zeros([B,D**3],device=coords.device, dtype=output.dtype).masked_scatter(mask>0, output).view(B,D,D,D)
        # sys.exit()
        if ctf is not None:
            output = torch.mean(output, -1)
            output = torch.fft.fftshift(torch.fft.irfft2(torch.fft.rfft2(torch.fft.ifftshift(output.float()))*torch.fft.fftshift(ctf)[..., :D//2+1]))

        return output

class TriPlaneGenerator(nn.Module):
    def __init__(self, in_dim, nlayers, hidden_dim, out_dim, activation, bias = True):
        super(TriPlaneGenerator, self).__init__()
        # MyLinear(nin, nout, bias = bias)
        layers = [
            TriLinear(in_dim, hidden_dim, bias = bias),
        ]
        for n in range(nlayers):
            layers.append(TriLinear(hidden_dim, hidden_dim, bias = bias))
        layers.append(
            TriLinear(hidden_dim, out_dim, bias = bias))
        layers.append(activation(beta=100))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        ret = self.main(x)
        return ret

class TriPlaneGeneratorv2(nn.Module):
    def __init__(self, in_dim, nlayers, hidden_dim, out_dim, activation, bias = True):
        super(TriPlaneGeneratorv2, self).__init__()
        # MyLinear(nin, nout, bias = bias)
        layers = [
            TriLinearv2(in_dim, hidden_dim, bias = bias),
        ]
        for n in range(nlayers):
            layers.append(TriLinearv2(hidden_dim, hidden_dim, bias = bias))
        layers.append(
            TriLinearv2(hidden_dim, out_dim, bias = bias))
        layers.append(activation(beta=100))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        ret = self.main(x)
        return ret

class ResidLinearMLP(nn.Module):
    def __init__(self, in_dim, nlayers, hidden_dim, out_dim, activation, bias = True):
        super(ResidLinearMLP, self).__init__()
        layers = [
            ResidLinear(in_dim, hidden_dim, bias = bias)
            if in_dim == hidden_dim
            else MyLinear(in_dim, hidden_dim, bias = bias),
            activation(inplace=True),
        ]
        for n in range(nlayers):
            layers.append(ResidLinear(hidden_dim, hidden_dim, bias = bias))
            layers.append(activation(inplace=True))
        layers.append(
            ResidLinear(hidden_dim, out_dim, bias = bias)
            if out_dim == hidden_dim
            else MyLinear(hidden_dim, out_dim, bias = bias)
        )
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        flat = x.view(-1, x.shape[-1])
        ret_flat = self.main(flat)
        ret = ret_flat.view(*x.shape[:-1], ret_flat.shape[-1])
        return ret


def half_linear(input, weight, bias):
    # print('half', input.shape, weight.shape)
    if bias is not None:
        return F.linear(input, weight.half(), bias.half())
    else:
        return F.linear(input, weight.half())


def single_linear(input, weight, bias):
    # print('single', input.shape, weight.shape)
    # assert input.shape[0] < 10000

    return F.linear(input, weight, bias)


def inverse_sigmoid(x):
    return torch.log(x/(1-x))


class MyLinear(nn.Linear):
    def forward(self, input):
        if input.dtype == torch.half:
            return half_linear(
                input, self.weight, self.bias
            )  # F.linear(input, self.weight.half(), self.bias.half())
        else:
            return single_linear(
                input, self.weight, self.bias
            )  # F.linear(input, self.weight, self.bias)

# class MLP(nn.Module):
#     def __init__(self, in_dim, nlayers, hidden_dim, out_dim, activation, bias = True):
#         super(MLP, self).__init__()
#         layers = [MyLinear(in_dim, hidden_dim, bias = bias), activation(inplace = True)]
#         for n in range(nlayers):
#             layers.append(MyLinear(hidden_dim, hidden_dim, bias = bias))
#             layers.append(activation(inplace=True))
#         layers.append(MyLinear(hidden_dim, out_dim, bias = bias))
#         self.main = nn.Sequential(*layers)

#     def forward(self, x):
#         return self.main(x)

class TriLinearv2(nn.Module):
    def __init__(self, nin, nout, bias = True):
        super(TriLinearv2, self).__init__()
        # self.linear = MyLinear(nin, nout, bias = bias)
        linear = MyLinear(nin, nout, bias = bias)
        # linear = nn.Linear(nin, nout, bias = bias)
        nn.init.constant_(linear.bias, 0.0)
        nn.init.normal_(linear.weight, 0.0, np.sqrt(2) / np.sqrt(nout))
        self.linear = nn.utils.weight_norm(linear)

    def forward(self, x):
        z = self.linear(x) + x
        return z

class TriLinear(nn.Module):
    def __init__(self, nin, nout, bias = True):
        super(TriLinear, self).__init__()
        # self.linear = MyLinear(nin, nout, bias = bias)
        linear = MyLinear(nin, nout, bias = bias)
        # linear = nn.Linear(nin, nout, bias = bias)
        nn.init.constant_(linear.bias, 0.0)
        nn.init.normal_(linear.weight, 0.0, np.sqrt(2) / np.sqrt(nout))
        self.linear = nn.utils.weight_norm(linear)

    def forward(self, x):
        z = self.linear(x)# + x
        return z

class ResidLinear(nn.Module):
    def __init__(self, nin, nout, bias = True):
        super(ResidLinear, self).__init__()
        self.linear = MyLinear(nin, nout, bias = bias)
        # self.linear = nn.utils.weight_norm(MyLinear(nin, nout))

    def forward(self, x):
        z = self.linear(x) + x
        return z


class MLP(nn.Module):
    def __init__(self, in_dim, nlayers, hidden_dim, out_dim, activation, bias = True):
        super(MLP, self).__init__()
        print(activation)
        layers = [MyLinear(in_dim, hidden_dim, bias = bias), activation(inplace = True)]
        for n in range(nlayers):
            layers.append(MyLinear(hidden_dim, hidden_dim, bias = bias))
            layers.append(activation(inplace=True))
        layers.append(MyLinear(hidden_dim, out_dim, bias = bias))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


# Adapted from soumith DCGAN
class ConvEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(ConvEncoder, self).__init__()
        ndf = hidden_dim
        self.main = nn.Sequential(
            # input is 1 x 64 x 64
            nn.Conv2d(in_dim, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf) x 32 x 32
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            # nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf*2) x 16 x 16
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            # nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf*4) x 8 x 8
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            # nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf*8) x 4 x 4
            nn.Conv2d(ndf * 8, out_dim, 4, 1, 0, bias=False),
            # state size. out_dims x 1 x 1
        )

    def forward(self, x):
        if x.shape[-1] % 64 != 0:
            pad_size = ((x//64+1)*64 - x)//2
            x = F.pad(x, [pad_size]*4)
        x = x.view(x.shape[0], -1, 64, 64)
        x = self.main(x)
        return x.view(x.size(0), -1)  # flatten


    
