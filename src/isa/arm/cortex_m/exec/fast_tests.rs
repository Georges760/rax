//! The fast loop against `step`: the same programs, run by `step` alone
//! and by `run_fast` with `step` for what it leaves, end in the same state.

use super::*;
use crate::isa::arm::common::cpu::ArmCpu;
use crate::isa::arm::common::memory::{ArmMemory, FlatMemory};
use crate::isa::arm::cortex_m::scb::CortexMVariant;

const CODE: u32 = 0x100;

fn m7(code: &[u16]) -> CortexMCpu {
    let mut memory = FlatMemory::new(0, 0x1_0000);
    let bytes: Vec<u8> = code.iter().flat_map(|h| h.to_le_bytes()).collect();
    memory.write(u64::from(CODE), &bytes).unwrap();
    let mut cpu = CortexMCpu::new(CortexMVariant::CortexM7, Box::new(memory));
    cpu.map_private_peripheral_bus(true);
    cpu.pc = CODE;
    cpu.sp_main = 0x8000;
    cpu
}

/// `n` steps of `step`.
fn by_step(cpu: &mut CortexMCpu, n: u64) {
    for _ in 0..n {
        cpu.step().unwrap();
    }
}

/// `n` steps of `run_fast`, with `step` for what it leaves; how many of them
/// ran in the fast loop.
fn by_fast(cpu: &mut CortexMCpu, n: u64) -> u64 {
    let (mut done, mut fast) = (0, 0);
    while done < n {
        let ran = cpu.run_fast(n - done);
        if ran == 0 {
            cpu.step().unwrap();
            done += 1;
        } else {
            done += ran;
            fast += ran;
        }
    }
    fast
}

fn assert_same(a: &CortexMCpu, b: &CortexMCpu) {
    let (ra, rb) = (a.export_regs(), b.export_regs());
    assert_eq!(ra.r, rb.r, "R0-R12");
    assert_eq!(
        (
            ra.msp, ra.psp, ra.lr, ra.pc, ra.xpsr, ra.primask, ra.control
        ),
        (
            rb.msp, rb.psp, rb.lr, rb.pc, rb.xpsr, rb.primask, rb.control
        )
    );
    assert_eq!(a.insn_count, b.insn_count);
    assert_eq!(a.cycle_count, b.cycle_count);
    assert_eq!(a.current_exception, b.current_exception);
    assert_eq!(a.systick().read_cvr(), b.systick().read_cvr());
    assert_eq!(a.systick().is_pending(), b.systick().is_pending());
    assert_eq!(a.nvic().read_iser(0), b.nvic().read_iser(0));
    let mut ma = vec![0; 0x1_0000];
    let mut mb = vec![0; 0x1_0000];
    a.memory().read(0, &mut ma).unwrap();
    b.memory().read(0, &mut mb).unwrap();
    assert!(ma == mb, "memory");
}

/// Runs `code` both ways for `n` steps; returns the steps run in the fast
/// loop.
fn agree(code: &[u16], n: u64, setup: impl Fn(&mut CortexMCpu)) -> u64 {
    let mut a = m7(code);
    let mut b = m7(code);
    setup(&mut a);
    setup(&mut b);
    by_step(&mut a, n);
    let fast = by_fast(&mut b, n);
    assert_same(&a, &b);
    fast
}

/// A loop of ALU, 32-bit, load, store, compare and IT instructions:
/// ten passes adding to r0, its value stored and loaded back.
const LOOP: [u16; 16] = [
    0x2000, // movs r0, #0
    0x210A, // movs r1, #10
    0x2201, // movs r2, #1
    0x0312, // lsls r2, r2, #12
    0x1840, // loop: adds r0, r0, r1
    0xEB00, 0x0481, // add.w r4, r0, r1, lsl #2
    0x6010, // str r0, [r2]
    0x6813, // ldr r3, [r2]
    0x2B14, // cmp r3, #20
    0xBFCC, // ite gt
    0x3801, // subgt r0, #1
    0x3002, // addle r0, #2
    0x3901, // subs r1, #1
    0xD1F5, // bne loop
    0xE7FE, // b .
];

#[test]
fn a_loop_runs_as_with_step() {
    let fast = agree(&LOOP, 200, |_| {});
    assert!(fast > 150, "{fast} steps in the fast loop");
    // and from each place: entered in the middle of IT blocks too
    for n in 1..140 {
        agree(&LOOP, n, |_| {});
    }
}

#[test]
fn calls_and_returns_through_the_stack() {
    let code = [
        0x2005, // movs r0, #5
        0xF000, 0xF801, // bl sub
        0xE7FE, // b .
        0xB500, // sub: push {lr}
        0x3001, // adds r0, #1
        0xBD00, // pop {pc}
    ];
    let fast = agree(&code, 30, |_| {});
    assert_eq!(fast, 30);
}

#[test]
fn a_private_peripheral_bus_access_is_left_to_step() {
    // movs r0, #1; movw r1, #0xE100; movt r1, #0xE000; str r0, [r1]: ISER0
    let code = [0x2001, 0xF24E, 0x1100, 0xF2CE, 0x0100, 0x6008, 0xE7FE];
    let mut cpu = m7(&code);
    assert_eq!(cpu.run_fast(10), 3, "up to the store");
    assert_eq!(cpu.pc, CODE + 10);
    cpu.step().unwrap();
    assert!(cpu.nvic().is_enabled(0));
    agree(&code, 10, |_| {});
}

#[test]
fn a_pending_interrupt_or_a_breakpoint_stops_nothing_from_starting() {
    let mut cpu = m7(&LOOP);
    cpu.nvic_mut().enable(3);
    cpu.nvic_mut().set_pending(3);
    assert_eq!(cpu.run_fast(10), 0);
    let mut cpu = m7(&LOOP);
    cpu.set_breakpoint(0x200).unwrap();
    assert_eq!(cpu.run_fast(10), 0);
}

#[test]
fn systick_raises_its_interrupt_after_the_same_instruction() {
    // SysTick every 7 cycles on the processor clock, its handler at 0x200:
    // movs r5, #9 ... adds r6, #1; bx lr
    let setup = |cpu: &mut CortexMCpu| {
        let handler: [u16; 2] = [0x3601, 0x4770]; // adds r6, #1; bx lr
        let bytes: Vec<u8> = handler.iter().flat_map(|h| h.to_le_bytes()).collect();
        cpu.memory_mut().write(0x200, &bytes).unwrap();
        cpu.memory_mut()
            .write(15 * 4, &0x201u32.to_le_bytes())
            .unwrap();
        cpu.systick_mut().write_rvr(6);
        cpu.systick_mut().write_csr(7);
    };
    let fast = agree(&LOOP, 300, setup);
    assert!(fast > 100, "{fast}");
}

#[test]
fn a_store_over_cached_code_runs_the_new_code() {
    // the first pass runs `movs r0, #1` at 0x100 and then writes
    // `movs r0, #7` (0x2007) over it; the second pass runs that
    let code = [
        0x2001, // movs r0, #1
        0x2900, // cmp r1, #0
        0xD107, // bne done
        0x2101, // movs r1, #1
        0x2220, // movs r2, #0x20
        0x0212, // lsls r2, r2, #8
        0x3207, // adds r2, #7
        0x2380, // movs r3, #0x80
        0x005B, // lsls r3, r3, #1
        0x801A, // strh r2, [r3]
        0xE7F4, // b 0x100
        0xE7FE, // done: b .
    ];
    let mut cpu = m7(&code);
    by_fast(&mut cpu, 40);
    assert_eq!(cpu.r(0), 7);
    agree(&code, 40, |_| {});
}

#[test]
fn a_write_from_elsewhere_forgets_the_code_there() {
    let mut cpu = m7(&[0x2001, 0xE7FE]); // movs r0, #1; b .
    by_fast(&mut cpu, 3);
    assert_eq!(cpu.r(0), 1);
    // another master writes movs r0, #9 there
    cpu.memory_mut()
        .write(u64::from(CODE), &0x2009u16.to_le_bytes())
        .unwrap();
    cpu.note_write(CODE, 2);
    cpu.pc = CODE;
    by_fast(&mut cpu, 3);
    assert_eq!(cpu.r(0), 9);
}

#[test]
fn the_run_stops_at_the_places_asked() {
    // the loop branches back to its `add.w`, at CODE + 10
    let mut cpu = m7(&LOOP);
    cpu.set_fast_stops(&[CODE + 10]);
    assert_eq!(cpu.run_fast(100), 5, "up to the `add.w`");
    // from there, up to its next pass there: nine instructions a pass
    assert_eq!(cpu.run_fast(100), 9);
    assert_eq!(cpu.pc, CODE + 10);
    cpu.set_fast_stops(&[]);
    assert!(cpu.run_fast(100) > 9);
}

#[test]
fn an_interrupt_pending_under_primask_leaves_the_loop_running() {
    let setup = |cpu: &mut CortexMCpu| {
        cpu.primask = true;
        cpu.nvic_mut().enable(3);
        cpu.nvic_mut().set_pending(3);
    };
    let fast = agree(&LOOP, 200, setup);
    assert!(fast > 150, "{fast} steps in the fast loop");
    // without PRIMASK it would be taken: nothing runs in the loop
    let mut cpu = m7(&LOOP);
    cpu.nvic_mut().enable(3);
    cpu.nvic_mut().set_pending(3);
    assert_eq!(cpu.run_fast(10), 0);
}
