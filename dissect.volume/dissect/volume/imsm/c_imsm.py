# Reference: mdadm super-intel.c (struct imsm_super, imsm_disk, imsm_dev, imsm_vol, imsm_map)
#
# The on-disk "Metadata Parameter Block" (MPB) of Intel Matrix Storage Manager / Intel RST
# firmware RAID. Only the fields a reader needs are named; fillers keep the packed offsets that
# super-intel.c defines (disk table at 0xD8, 48 bytes per disk; imsm_dev 80 bytes before its
# imsm_vol; imsm_vol 32 bytes before its first imsm_map; imsm_map 48 bytes before disk_ord_tbl).
from __future__ import annotations

from dissect.cstruct import cstruct

imsm_def = """
#define MAX_SIGNATURE_LENGTH    32
#define MAX_RAID_SERIAL_LEN     16

/* disk status flags (imsm_disk.status) */
#define SPARE_DISK              0x01
#define CONFIGURED_DISK         0x02
#define FAILED_DISK             0x04
#define USABLE_DISK             0x08
#define JOURNAL_DISK            0x2000000

/* imsm_map.map_state */
#define IMSM_T_STATE_NORMAL     0
#define IMSM_T_STATE_UNINITIALIZED 1
#define IMSM_T_STATE_DEGRADED   2
#define IMSM_T_STATE_FAILED     3

/* imsm_map.raid_level */
#define IMSM_T_RAID0            0
#define IMSM_T_RAID1            1
#define IMSM_T_RAID5            5

struct imsm_disk {
    char    serial[MAX_RAID_SERIAL_LEN];    /* 0x00 */
    uint32  total_blocks_lo;                /* 0x10 */
    uint32  scsi_id;                        /* 0x14 */
    uint32  status;                         /* 0x18 */
    uint32  owner_cfg_num;                  /* 0x1C */
    uint32  total_blocks_hi;                /* 0x20 */
    uint32  filler[3];                      /* 0x24 */
};                                          /* 0x30 */

struct imsm_super {
    char    sig[MAX_SIGNATURE_LENGTH];      /* 0x00 "Intel Raid ISM Cfg Sig. " + version */
    uint32  check_sum;                      /* 0x20 */
    uint32  mpb_size;                       /* 0x24 */
    uint32  family_num;                     /* 0x28 */
    uint32  generation_num;                 /* 0x2C */
    uint32  error_log_size;                 /* 0x30 */
    uint32  attributes;                     /* 0x34 */
    uint8   num_disks;                      /* 0x38 */
    uint8   num_raid_devs;                  /* 0x39 */
    uint8   error_log_pos;                  /* 0x3A */
    uint8   fill[1];                        /* 0x3B */
    uint32  cache_size;                     /* 0x3C */
    uint32  orig_family_num;                /* 0x40 */
    uint32  pwr_cycle_count;                /* 0x44 */
    uint32  bbm_log_size;                   /* 0x48 */
    uint16  num_raid_devs_created;          /* 0x4C */
    uint16  filler1;                        /* 0x4E */
    uint64  creation_time;                  /* 0x50 */
    uint32  filler[32];                     /* 0x58 */
};                                          /* 0xD8: imsm_disk[num_disks] follows */

struct imsm_map {
    uint32  pba_of_lba0_lo;                 /* 0x00 start of this volume on each member, sectors */
    uint32  blocks_per_member_lo;           /* 0x04 */
    uint32  num_data_stripes_lo;            /* 0x08 */
    uint16  blocks_per_strip;               /* 0x0C chunk size, sectors */
    uint8   map_state;                      /* 0x0E */
    uint8   raid_level;                     /* 0x0F */
    uint8   num_members;                    /* 0x10 */
    uint8   num_domains;                    /* 0x11 */
    uint8   failed_disk_num;                /* 0x12 */
    uint8   ddf;                            /* 0x13 */
    uint32  pba_of_lba0_hi;                 /* 0x14 */
    uint32  blocks_per_member_hi;           /* 0x18 */
    uint32  num_data_stripes_hi;            /* 0x1C */
    uint32  filler[4];                      /* 0x20 */
};                                          /* 0x30: uint32 disk_ord_tbl[num_members] follows */

struct imsm_vol {
    uint32  curr_migr_unit_lo;              /* 0x00 */
    uint32  checkpoint_id;                  /* 0x04 */
    uint8   migr_state;                     /* 0x08 */
    uint8   migr_type;                      /* 0x09 */
    uint8   dirty;                          /* 0x0A */
    uint8   fs_state;                       /* 0x0B */
    uint16  verify_errors;                  /* 0x0C */
    uint16  bad_blocks;                     /* 0x0E */
    uint32  curr_migr_unit_hi;              /* 0x10 */
    uint32  filler[3];                      /* 0x14 */
};                                          /* 0x20: imsm_map map[1 + (migr_state != 0)] follows */

struct imsm_dev {
    char    volume[MAX_RAID_SERIAL_LEN];    /* 0x00 */
    uint32  size_low;                       /* 0x10 volume size, sectors */
    uint32  size_high;                      /* 0x14 */
    uint32  status;                         /* 0x18 */
    uint32  reserved_blocks;                /* 0x1C */
    uint8   migr_priority;                  /* 0x20 */
    uint8   num_sub_vols;                   /* 0x21 */
    uint8   tid;                            /* 0x22 */
    uint8   cng_master_disk;                /* 0x23 */
    uint16  cache_policy;                   /* 0x24 */
    uint8   cng_state;                      /* 0x26 */
    uint8   cng_sub_state;                  /* 0x27 */
    uint16  my_vol_raid_dev_num;            /* 0x28 */
    uint8   nv_cache_mode;                  /* 0x2A */
    uint8   nv_cache_flags;                 /* 0x2B */
    uint32  nvc_vol_orig_family_num;        /* 0x2C */
    uint16  nvc_vol_raid_dev_num;           /* 0x30 */
    uint8   rwh_policy;                     /* 0x32 */
    char    jd_serial[MAX_RAID_SERIAL_LEN]; /* 0x33 */
    uint8   filler1;                        /* 0x43 */
    uint32  filler[3];                      /* 0x44 */
};                                          /* 0x50: imsm_vol follows */
"""

c_imsm = cstruct().load(imsm_def)

MPB_SIGNATURE = b"Intel Raid ISM Cfg Sig. "
SECTOR_SIZE = 512
IMSM_ORD_REBUILD = 1 << 24
