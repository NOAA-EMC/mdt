import base64
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pytest
import xarray as xr

from mdt.tasks.data import save_data


class TestSaveData(unittest.TestCase):
    """Round-trip and validation tests for save_data across Zarr and Icechunk backends."""

    def setUp(self):
        # Create a temporary directory for test stores
        self.test_dir = tempfile.mkdtemp()

        # Create a mock/dummy dataset
        self.ds = xr.Dataset(
            {
                "temperature": (["time", "y", "x"], np.random.rand(3, 4, 5)),
            },
            coords={
                "time": [1, 2, 3],
                "y": [10, 20, 30, 40],
                "x": [100, 110, 120, 130, 140],
            },
        )

    def tearDown(self):
        # Clean up temporary directory
        shutil.rmtree(self.test_dir)

    def test_save_zarr_success(self):
        url = os.path.join(self.test_dir, "test_store.zarr")

        # Save to Zarr
        save_data(name="test_zarr_task", data=self.ds, backend="zarr", url=url)

        # Verify Zarr store exists and matches original data
        assert os.path.exists(url)
        ds_loaded = xr.open_zarr(url)
        xr.testing.assert_equal(self.ds, ds_loaded)

    def test_save_icechunk_success(self):
        try:
            import icechunk
        except ImportError:
            self.skipTest("icechunk not installed")

        url = os.path.join(self.test_dir, "test_store_icechunk")

        # Save to Icechunk
        save_data(name="test_icechunk_task", data=self.ds, backend="icechunk", url=url)

        # Verify repository was committed to
        assert os.path.exists(url)

        storage = icechunk.local_filesystem_storage(url)
        repo = icechunk.Repository.open(storage)
        session = repo.readonly_session(branch="main")
        ds_loaded = xr.open_zarr(session.store, consolidated=False)

        xr.testing.assert_equal(self.ds["temperature"], ds_loaded["temperature"])

    def test_save_invalid_backend(self):
        url = os.path.join(self.test_dir, "test_store.zarr")
        with pytest.raises(ValueError, match="Unsupported save backend"):
            save_data(name="test_invalid", data=self.ds, backend="invalid_backend", url=url)

    def test_save_invalid_type(self):
        url = os.path.join(self.test_dir, "test_store.zarr")
        with pytest.raises(TypeError):
            save_data(name="test_invalid_type", data="not_a_dataset", backend="zarr", url=url)

    def test_save_zarr_drops_none_grib_metadata_scalar(self):
        """grib2io attaches scalar object coords like typeOfAerosol=None; save must not fail."""
        ds = self.ds.assign_coords(typeOfAerosol=np.array(None, dtype=object))
        ds["typeOfAerosol"].attrs["grib_name"] = "typeOfAerosol"
        url = os.path.join(self.test_dir, "grib_meta.zarr")

        save_data(name="test_none_scalar", data=ds, backend="zarr", url=url)

        ds_loaded = xr.open_zarr(url)
        assert "typeOfAerosol" not in ds_loaded.variables
        xr.testing.assert_equal(self.ds["temperature"], ds_loaded["temperature"])
        # The caller's dataset must be unchanged.
        assert "typeOfAerosol" in ds.variables

    def test_save_zarr_converts_none_in_string_and_numeric_object_vars(self):
        ds = self.ds.copy()
        ds["site"] = ("site_id", np.array(["A1", None, "B2"], dtype=object))
        ds["flag"] = ("site_id", np.array([1, None, 3], dtype=object))
        ds = ds.assign_coords(site_id=[0, 1, 2])
        url = os.path.join(self.test_dir, "mixed_object.zarr")

        save_data(name="test_mixed_object", data=ds, backend="zarr", url=url)

        ds_loaded = xr.open_zarr(url)
        assert ds_loaded["site"].values.tolist() == ["A1", "", "B2"]
        np.testing.assert_allclose(ds_loaded["flag"].values, [1.0, np.nan, 3.0])

    def test_save_zarr_dataarray_with_none_metadata_coord(self):
        da = self.ds["temperature"].assign_coords(typeOfAerosol=np.array(None, dtype=object))
        url = os.path.join(self.test_dir, "da_meta.zarr")

        save_data(name="test_da_none_scalar", data=da, backend="zarr", url=url)

        ds_loaded = xr.open_zarr(url)
        assert "typeOfAerosol" not in ds_loaded.variables

    def test_save_zarr_unsupported_object_values_raise(self):
        ds = self.ds.assign_coords(bad=np.array({"a": 1}, dtype=object))
        url = os.path.join(self.test_dir, "bad_object.zarr")

        with pytest.raises(ValueError, match="Cannot serialize variable 'bad'"):
            save_data(name="test_bad_object", data=ds, backend="zarr", url=url)

    def test_save_zarr_unwraps_grib2metadata_objects(self):
        """grib2io's backend stores Grib2Metadata objects in coords like typeOfAerosol."""
        pytest.importorskip("grib2io")
        from grib2io.templates import Grib2Metadata

        meta = Grib2Metadata(0)
        ds = self.ds.assign_coords(typeOfAerosol=np.array(meta, dtype=object))
        url = os.path.join(self.test_dir, "grib2meta.zarr")

        save_data(name="test_grib2meta", data=ds, backend="zarr", url=url)

        ds_loaded = xr.open_zarr(url)
        assert int(ds_loaded["typeOfAerosol"].values) == 0
        assert ds_loaded["typeOfAerosol"].dtype != object
        # Caller's dataset unchanged.
        assert isinstance(ds["typeOfAerosol"].values.item(), Grib2Metadata)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="Inline virtual ingestion requires Python 3.12+")
def test_inline_and_virtual_chunks_round_trip(tmp_path):
    """Preserve inline coordinates and mixed data through the Icechunk writer."""
    icechunk = pytest.importorskip("icechunk")
    pytest.importorskip("virtualizarr")
    from obspec_utils.registry import ObjectStoreRegistry
    from obstore.store import LocalStore
    from virtualizarr import open_virtual_dataset
    from virtualizarr.parsers import KerchunkJSONParser

    source = tmp_path / "data.bin"
    source.write_bytes(np.array([30, 40], dtype="<i4").tobytes())
    refs = {".zgroup": '{"zarr_format": 2}', ".zattrs": "{}"}
    for name, chunks, values in (("time", [4], [0, 1, 2, 3]), ("data", [2], [10, 20])):
        refs[f"{name}/.zarray"] = json.dumps(
            {
                "zarr_format": 2,
                "shape": [4],
                "chunks": chunks,
                "dtype": "<i4",
                "compressor": None,
                "fill_value": None,
                "order": "C",
                "filters": None,
            }
        )
        refs[f"{name}/.zattrs"] = '{"_ARRAY_DIMENSIONS": ["time"]}'
        refs[f"{name}/0"] = "base64:" + base64.b64encode(np.array(values, dtype="<i4").tobytes()).decode("ascii")
    refs["data/1"] = [source.as_uri(), 0, 8]
    manifest = tmp_path / "refs.json"
    manifest.write_text(json.dumps({"version": 1, "refs": refs}))
    prefix = tmp_path.as_uri() + "/"
    registry = ObjectStoreRegistry()
    registry.register(prefix, LocalStore(prefix=str(tmp_path)))
    virtual = open_virtual_dataset(url=manifest.as_uri(), registry=registry, parser=KerchunkJSONParser(), loadable_variables=[])

    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(icechunk.VirtualChunkContainer(url_prefix=prefix, store=icechunk.local_filesystem_store(str(tmp_path))))
    repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "icechunk")),
        config=config,
        authorize_virtual_chunk_access={prefix: icechunk.credentials.LocalFileSystemAccess},
    )
    session = repo.writable_session("main")
    virtual.virtualize.to_icechunk(session.store)
    session.commit("Inline and virtual reference test")
    with xr.open_zarr(repo.readonly_session("main").store, consolidated=False, chunks=None) as result:
        np.testing.assert_array_equal(result["time"].values, [0, 1, 2, 3])
        np.testing.assert_array_equal(result["data"].values, [10, 20, 30, 40])


if __name__ == "__main__":
    unittest.main()
