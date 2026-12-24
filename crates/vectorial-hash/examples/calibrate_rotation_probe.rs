//! Does `calibrate`'s kept-tree arm actually relocate anything after its first sample?
//!
//! `frame_costs` measures each arm with `common::measure(4, ..)`, which runs the closure four
//! times. The GRID arm rotates its destinations every run, with a comment saying why: *"each
//! repetition must move the item from wherever the last one left it"*. The TREE arm does not —
//! it moves every mover to a fixed `dests[j]`. So on runs 2, 3 and 4 it moves each item to the
//! place it already is, and `update_ref` is O(1) precisely when the item has not left its leaf.
//!
//! That is not a timing question, so contention cannot touch the answer: count the restructures.
//! A relocation that leaves a leaf can split or merge one; a move to the item's own position
//! cannot. Run with `--features struct-stats`.
//!
//! ```bash
//! cargo run -p vectorial-hash --example calibrate_rotation_probe --release --features struct-stats
//! ```
use vectorial_hash::{Point3, Positioned3, Tree3, Aabb};

#[derive(Clone, Copy)]
struct P { p: Point3 }
impl Positioned3 for P { fn position(&self) -> Point3 { self.p } }

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1); self.0 }
    fn r(&mut self, a: f64, b: f64) -> f64 { a + (self.next() >> 11) as f64 / (1u64 << 53) as f64 * (b - a) }
}

const W: f64 = 1000.0;
fn world() -> Aabb { Aabb::new(0.0, 0.0, 0.0, W, W, W) }

fn main() {
    const N: usize = 20_000;
    let mut r = Lcg(0xBEEF);
    let items: Vec<P> = (0..N).map(|_| P { p: Point3::new(r.r(0.0, W), r.r(0.0, W), r.r(0.0, W)) }).collect();
    let dests: Vec<Point3> = (0..N).map(|_| Point3::new(r.r(0.0, W), r.r(0.0, W), r.r(0.0, W))).collect();

    for rotate in [false, true] {
        let mut tree = Tree3::new(world(), 8);
        let refs: Vec<_> = items.iter().filter_map(|it| tree.insert_ref(*it)).collect();
        println!("\n{} destinations ({}):",
                 if rotate { "ROTATING" } else { "FIXED" },
                 if rotate { "what the grid arm does" } else { "what calibrate's tree arm does" });
        for sample in 0..4 {
            #[cfg(feature = "struct-stats")]
            let _ = vectorial_hash::restructure::reset();
            for j in 0..items.len() {
                let d = if rotate { dests[(j + sample * 977) % N] } else { dests[j] };
                tree.update_ref(refs[j], |c| c.p = d);
            }
            #[cfg(feature = "struct-stats")]
            {
                let (splits, merges) = vectorial_hash::restructure::counts();
                println!("  sample {sample}: splits {splits:>6}  merges {merges:>6}");
            }
            #[cfg(not(feature = "struct-stats"))]
            println!("  sample {sample}: (build with --features struct-stats to see the counts)");
        }
    }
    println!("\nIf the FIXED block goes quiet after sample 0 while ROTATING keeps working, then");
    println!("`calibrate` has been charging the kept tree for one real relocation and three");
    println!("no-ops while charging the kept grid for four -- which biases the crossover it");
    println!("fits toward the tree, i.e. pushes `rebuild_query_ratio` UP.");
}
