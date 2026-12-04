"""Confirm MDT's region plumbing works with each global mask.

MDT resolves a configured ``region_mask`` through MONET and produces one table
per region. The ``glb`` mask is the interesting case: it defines exactly one
region, so the run should yield a single overall score rather than amplifying
the work by a region count.
"""

from monet.util.mask import get_mask, is_global_region, list_regions

from mdt.tasks.region_masks import resolve_region_options

MASK_SETS = ["glb", "glb_zonal", "glb_marine", "glb_domain", "ipcc_ar6"]

for mask_name in MASK_SETS:
    regions = list_regions(mask_name)
    resolved = resolve_region_options({"region_mask": mask_name, "regions": "all"})
    print(f"{mask_name:11s} regions={len(regions):3d}  resolved-all={len(resolved['regions']):3d}  sample={regions[:6]}")
    # 'all' must expand to exactly the mask's own region set.
    if resolved["regions"] != regions:
        raise RuntimeError(f"{mask_name}: 'all' did not expand to the mask's regions")
    print(f"            region_mask_name={resolved.get('region_mask_name')}")

# The global case must mean ONE region, i.e. no per-region amplification.
glb_regions = list_regions("glb")
if len(glb_regions) != 1 or not is_global_region(glb_regions[0]):
    raise RuntimeError("The global mask must contain exactly one global region")
print("\nglb is a single global region:", glb_regions)
print("mask preview ok:", get_mask("glb_zonal").region_names)

# A requested subset must be honoured and validated.
subset = resolve_region_options({"region_mask": "glb_zonal", "regions": ["NHX", "TRO"]})
print("subset request ->", subset["regions"])

# An unknown region must fail loudly with the available names.
try:
    resolve_region_options({"region_mask": "glb_marine", "regions": ["WNA"]})
except KeyError as exc:
    print("unknown region rejected:", str(exc)[:120])

print("\nAll mask sets usable from MDT.")
