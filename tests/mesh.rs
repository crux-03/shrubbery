//! Low-poly backend checks over every bundled `*.shrubbery.ron` asset.
mod common;

use common::{discover_assets, load_shrubbery_settings};
use shrubbery_voxel::{
    mesh::{LowPolyMesh, LowPolySettings},
    prelude::*,
};

const SEEDS: [u64; 3] = [0, 42, 0xDEAD_BEEF];

fn meshes() -> impl Iterator<Item = (String, u64, ShrubberyGenerator, LowPolyMesh)> {
    let settings = LowPolySettings::default();
    discover_assets().into_iter().flat_map(move |name| {
        let tree = load_shrubbery_settings(&name);
        let settings = settings.clone();

        SEEDS.into_iter().map(move |seed| {
            let generator = ShrubberyGenerator::generate(seed, &tree);
            let mesh = generator.meshify(&settings);
            (name.clone(), seed, generator, mesh)
        })
    })
}

#[test]
fn every_asset_produces_valid_geometry() {
    for (name, seed, _, mesh) in meshes() {
        assert!(!mesh.is_empty(), "{name} seed {seed}: empty mesh");
        assert_eq!(mesh.positions.len() % 3, 0, "{name}: not a triangle list");
        assert_eq!(mesh.positions.len(), mesh.normals.len());
        assert_eq!(mesh.positions.len(), mesh.voxel_ids.len());

        assert!(
            mesh.positions.iter().all(|p| p.is_finite()),
            "{name} seed {seed}: non-finite position"
        );

        for (i, n) in mesh.normals.iter().enumerate() {
            assert!(
                (n.length() - 1.0).abs() < 1e-3,
                "{name} seed {seed}: normal {i} not unit: {n:?}"
            );
        }

        // Stored normals must agree with the winding (counter-clockwise front faces).
        for (tri, n) in mesh.positions.chunks(3).zip(mesh.normals.chunks(3)) {
            let geometric = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
            assert!(
                geometric.dot(n[0]) > 0.0,
                "{name} seed {seed}: winding/normal mismatch"
            );
        }
    }
}

#[test]
fn same_seed_same_mesh() {
    let settings = LowPolySettings::default();
    for name in discover_assets() {
        let tree = load_shrubbery_settings(&name);
        let a = ShrubberyGenerator::generate(7, &tree).meshify(&settings);
        let b = ShrubberyGenerator::generate(7, &tree).meshify(&settings);
        assert_eq!(a, b, "{name}: meshify not deterministic");
    }
}

#[test]
fn meshify_is_independent_of_voxelize() {
    let settings = LowPolySettings::default();
    for name in discover_assets() {
        let tree = load_shrubbery_settings(&name);
        let mut generator = ShrubberyGenerator::generate(7, &tree);

        let before = generator.meshify(&settings);
        let again = generator.meshify(&settings);

        generator.voxelize();
        let after = generator.meshify(&settings);

        assert_eq!(before, again, "{name}: meshify mutated generator state");
        assert_eq!(before, after, "{name}: voxelize changed meshify output");
    }
}

#[test]
fn mesh_stays_near_voxel_footprint() {
    for (name, seed, mut generator, mesh) in meshes() {
        let voxels = generator.voxelize();
        let (vmin, vmax) = voxels
            .iter()
            .fold((glam::IVec3::MAX, glam::IVec3::MIN), |(lo, hi), (p, _)| {
                (lo.min(*p), hi.max(*p))
            });
        let (vmin, vmax) = (vmin.as_vec3(), vmax.as_vec3() + 1.0);
        let slack = 3.0;
        for p in &mesh.positions {
            assert!(
                p.cmpge(vmin - slack).all() && p.cmple(vmax + slack).all(),
                "{name} seed {seed}: vertex {p:?} outside voxel bounds {vmin:?}..{vmax:?}"
            );
        }
    }
}
