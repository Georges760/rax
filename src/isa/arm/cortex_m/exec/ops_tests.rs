//! The pre-decoded instructions against their handlers: every 16-bit
//! encoding that has an op, and a sample of the 32-bit ones, run both ways
//! from the same random states, end in the same state, and are refused in
//! the same cases.

use super::*;
use crate::isa::arm::common::memory::{ArmMemory, FlatMemory};
use crate::isa::arm::cortex_m::exec::XPSR_T;
use crate::isa::arm::cortex_m::scb::CortexMVariant;

const MEMORY: u32 = 0x4000;
const CODE: u32 = 0x2000;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    /// A register value: often an address in the memory, aligned or not.
    fn value(&mut self) -> u32 {
        match self.next() % 5 {
            0 => self.next(),
            1 => self.next() % MEMORY,
            2 => (self.next() % MEMORY) & !3,
            3 => self.next() % 64,
            _ => 0xFFFF_FF00 | self.next(),
        }
    }
}

struct Pair {
    a: CortexMCpu,
    b: CortexMCpu,
    image: Vec<u8>,
}

impl Pair {
    fn new(variant: CortexMVariant, rng: &mut Rng) -> Self {
        let image: Vec<u8> = (0..MEMORY).map(|_| rng.next() as u8).collect();
        let cpu = || CortexMCpu::new(variant, Box::new(FlatMemory::new(0, MEMORY as usize)));
        Pair {
            a: cpu(),
            b: cpu(),
            image,
        }
    }

    /// Both cores in the same random state, the memory as the image.
    fn randomize(&mut self, rng: &mut Rng) {
        let regs: [u32; 13] = std::array::from_fn(|_| rng.value());
        let (lr, sp_main) = (rng.value(), rng.value() & !3);
        let xpsr = (rng.next() & 0xF800_0000) | XPSR_T;
        for cpu in [&mut self.a, &mut self.b] {
            cpu.regs = regs;
            cpu.lr = lr;
            cpu.sp_main = sp_main;
            cpu.xpsr = xpsr;
            cpu.memory_mut().write(0, &self.image).unwrap();
        }
    }

    /// Runs the instruction both ways from a random state: pre-decoded on
    /// `a`, by its handler on `b`.
    fn agree(&mut self, rng: &mut Rng, op: Op, insn: u32, wide: bool) {
        self.randomize(rng);
        let done_a = run(&mut self.a, op, wide);
        let done_b = run(&mut self.b, Op::Handler { insn, saved: false }, wide);
        let what = format!("{insn:#010x} as {op:?}");
        assert_eq!(done_a, done_b, "{what}: ran");
        let (a, b) = (&self.a, &self.b);
        assert_eq!(a.regs, b.regs, "{what}: R0-R12");
        assert_eq!(
            (a.sp_main, a.lr, a.pc, a.xpsr),
            (b.sp_main, b.lr, b.pc, b.xpsr),
            "{what}: SP, LR, PC, xPSR"
        );
        let mut ma = vec![0; MEMORY as usize];
        let mut mb = vec![0; MEMORY as usize];
        a.memory().read(0, &mut ma).unwrap();
        b.memory().read(0, &mut mb).unwrap();
        assert!(ma == mb, "{what}: memory");
    }
}

/// The instruction at CODE as the fast loop runs it; whether it ran (else
/// PC is back on it).
fn run(cpu: &mut CortexMCpu, op: Op, wide: bool) -> bool {
    cpu.fast = true;
    cpu.insn_addr = CODE;
    cpu.pc = CODE + if wide { 4 } else { 2 };
    let done = match op {
        Op::Handler { insn, saved } => cpu.run_handler(insn, wide, saved, false),
        op => cpu.run_op(op).is_ok(),
    };
    if !done {
        cpu.pc = CODE;
    }
    cpu.fast = false;
    done
}

/// Every 16-bit encoding with an op, from `states` random states each;
/// how many had one.
fn all_narrow(variant: CortexMVariant, states: u32) -> usize {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut pair = Pair::new(variant, &mut rng);
    let mut count = 0;
    for hw in 0..=0xFFFFu16 {
        if hw >> 11 >= 0b11101 {
            continue;
        }
        let Some(op) = pair.a.predecode(CODE, hw, 0, false) else {
            continue;
        };
        count += 1;
        for _ in 0..states {
            pair.agree(&mut rng, op, u32::from(hw), false);
        }
    }
    count
}

#[test]
fn every_narrow_op_runs_as_its_handler() {
    let count = all_narrow(CortexMVariant::CortexM7, 4);
    assert!(count > 40_000, "{count} encodings");
    // Armv6-M: no CBZ, CBNZ
    all_narrow(CortexMVariant::CortexM0, 1);
}

#[test]
fn wide_ops_run_as_their_handlers() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut pair = Pair::new(CortexMVariant::CortexM7, &mut rng);
    let mut count = 0;
    for _ in 0..300_000 {
        let hw1 = 0xE800 + (rng.next() % 0x1800) as u16;
        let hw2 = rng.next() as u16;
        let Some(op) = pair.a.predecode(CODE, hw1, hw2, true) else {
            continue;
        };
        count += 1;
        let insn = (u32::from(hw1) << 16) | u32::from(hw2);
        for _ in 0..3 {
            pair.agree(&mut rng, op, insn, true);
        }
    }
    assert!(count > 50_000, "{count} encodings");
    // and none on Armv6-M
    let m0 = CortexMCpu::new(CortexMVariant::CortexM0, Box::new(FlatMemory::new(0, 16)));
    assert!(m0.predecode(CODE, 0xF000, 0xF800, true).is_none());
}

#[test]
fn entries_stay_small() {
    assert_eq!(std::mem::size_of::<Op>(), 8);
}
