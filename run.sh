python /storage/chengyiran/conformation_result/cryostar_tensoRF/cryoNeFEN_latest/train_triplane_TV_v3.py \
    /storage/chengyiran/conformation_result/cryostar_tensoRF/cryoNeFEN/script/10492_c3/data/cryosparc_change.star \
    -n 50 \
    --split 1 \
    --Apix 1.061 \
    -o /storage/chengyiran/conformation_result/cryostar_tensoRF/cryoNeFEN_latest/script/10492_TV/Triplane_TV_v6/ \
    --mask /storage/chengyiran/conformation_result/cryostar_tensoRF/cryoNeFEN/script/10492_c3/data/J33_004_volume_mask_refine.mrc\
    --lr 1e-4 \
    --pe-type triplane_ver1 \
    --lazy \
    --plane-dim 16 \
    --range 0.3 0.7 \
    --hard-concat \
    --tv-weight 1e-3 \
    --l1-weight 0
