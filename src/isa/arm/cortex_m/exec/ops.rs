//! Pre-decoded instructions for the fast loop: the common forms, decoded
//! once into an [`Op`] with their registers, immediates and targets, then
//! run from it without the decoding `execute16` and `execute32` repeat at
//! each pass (encodings of A5.2 and A5.3, semantics of A7.7, as in the
//! handlers).
//!
//! An instruction is taken only in a form the handlers cannot find
//! UNDEFINED, with its operands in R0-R12 or LR: SP only as the base of a
//! load or store and in the SP arithmetic, PC only through the addresses
//! and targets computed here. It runs only outside an IT block, where the
//! 16-bit forms set the flags. Its accesses come before any register
//! write, so one refused leaves the registers as they were.

use super::Fault;
use super::alu::{self, Shift};
use super::control::branch_offset24;
use crate::isa::arm::cortex_m::cpu::CortexMCpu;

/// The operation of an ALU instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Alu {
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Add,
    Adc,
    Sbc,
    Sub,
    Rsb,
    Mov,
    Mvn,
}

/// An ALU instruction sets the flags (V for the arithmetic only)...
pub(super) const SETS: u8 = 1;
/// ...writes Rd (else it is a compare or a test)...
pub(super) const WRITES: u8 = 2;
/// ...and, logical on an immediate, makes C the immediate's bit 31 (else C
/// is the carry of the shift, or unchanged).
pub(super) const IMM_CARRY: u8 = 4;

/// A pre-decoded instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Op {
    /// Rd = Rn op imm, `dn` holding d << 4 | n.
    Imm {
        alu: Alu,
        flags: u8,
        dn: u8,
        imm: u32,
    },
    /// Rd = Rn op Shift_C(Rm, shift, amount).
    Reg {
        alu: Alu,
        flags: u8,
        d: u8,
        n: u8,
        m: u8,
        shift: Shift,
        amount: u8,
    },
    /// Rdn = Shift_C(Rdn, shift, Rm<7:0>), setting N, Z and C.
    ShiftReg {
        shift: Shift,
        dn: u8,
        m: u8,
    },
    /// Rdn = Rdn * Rm, setting N and Z.
    Muls {
        dn: u8,
        m: u8,
    },
    /// Rd<31:16> = imm.
    Movt {
        d: u8,
        imm: u16,
    },
    /// Rd = Rm's low halfword or byte, extended: 0 SXTH, 1 SXTB, 2 UXTH,
    /// 3 UXTB.
    Extend {
        kind: u8,
        d: u8,
        m: u8,
    },
    /// Rt = the `size` bytes at Rn + offset (Rn 13: SP), sign-extended if
    /// `signed`.
    Load {
        size: u8,
        signed: bool,
        t: u8,
        n: u8,
        offset: u16,
    },
    /// The `size` low bytes of Rt to Rn + offset.
    Store {
        size: u8,
        t: u8,
        n: u8,
        offset: u16,
    },
    /// Rt = the `size` bytes at Rn + (Rm << shift).
    LoadReg {
        size: u8,
        signed: bool,
        t: u8,
        n: u8,
        m: u8,
        shift: u8,
    },
    /// The `size` low bytes of Rt to Rn + (Rm << shift).
    StoreReg {
        size: u8,
        t: u8,
        n: u8,
        m: u8,
        shift: u8,
    },
    /// Rt = the word at `address` (LDR literal).
    LoadLiteral {
        t: u8,
        address: u32,
    },
    Branch {
        target: u32,
    },
    BranchCond {
        cond: u8,
        target: u32,
    },
    /// BL: LR = the next instruction's address, with bit 0 set.
    BranchLink {
        target: u32,
    },
    /// CBZ, CBNZ.
    CompareBranch {
        nonzero: bool,
        n: u8,
        target: u32,
    },
    /// BX Rm; BLX Rm with `link`.
    BranchExchange {
        link: bool,
        m: u8,
    },
    /// SP = SP + delta.
    AdjustSp {
        delta: i32,
    },
    /// Rd = SP + imm.
    AddSp {
        d: u8,
        imm: u16,
    },
    /// Not pre-decoded: the encoding, for `execute16` or `execute32`;
    /// `saved` for an access that loads the PC, which can still be refused
    /// once registers are written (the registers are saved before it).
    Handler {
        insn: u32,
        saved: bool,
    },
    /// For `step`.
    Stop,
}

/// R0-R12 or LR.
fn general(r: u32) -> bool {
    r != 13 && r != 15
}

/// The ALU operation of the `op` field of A5.3.1 and A5.3.11; ORR and ORN
/// with Rn = PC are MOV and MVN.
fn alu32(op: u32, n: u32) -> Option<Alu> {
    Some(match op {
        0b0000 => Alu::And,
        0b0001 => Alu::Bic,
        0b0010 if n == 15 => Alu::Mov,
        0b0010 => Alu::Orr,
        0b0011 if n == 15 => Alu::Mvn,
        0b0011 => Alu::Orn,
        0b0100 => Alu::Eor,
        0b1000 => Alu::Add,
        0b1010 => Alu::Adc,
        0b1011 => Alu::Sbc,
        0b1101 => Alu::Sub,
        0b1110 => Alu::Rsb,
        _ => return None,
    })
}

/// The flags of a 32-bit ALU instruction with these registers (`m`
/// `None` for an immediate), `None` for the forms left to the handlers:
/// TST, TEQ, CMN and CMP (Rd = PC with S), and Rd, Rn and Rm in R0-R12 or
/// LR otherwise.
fn alu32_flags(alu: Alu, op: u32, s: bool, n: u32, d: u32, m: Option<u32>) -> Option<u8> {
    let compare = d == 15 && matches!(op, 0b0000 | 0b0100 | 0b1000 | 0b1101);
    let moves = matches!(alu, Alu::Mov | Alu::Mvn);
    let ok =
        (compare && s || !compare && general(d)) && (moves || general(n)) && m.is_none_or(general);
    ok.then_some(u8::from(s) * SETS | if compare { 0 } else { WRITES })
}

impl CortexMCpu {
    /// The pre-decoded form of the instruction at `address`, if it has one.
    pub(super) fn predecode(&self, address: u32, hw1: u16, hw2: u16, wide: bool) -> Option<Op> {
        if wide {
            self.predecode32(address, (u32::from(hw1) << 16) | u32::from(hw2))
        } else {
            self.predecode16(address, u32::from(hw1))
        }
    }

    fn predecode16(&self, address: u32, insn: u32) -> Option<Op> {
        let pc = address.wrapping_add(4);
        let (d, n, m) = (
            (insn & 7) as u8,
            ((insn >> 3) & 7) as u8,
            ((insn >> 6) & 7) as u8,
        );
        let dn8 = ((insn >> 8) & 7) as u8;
        let imm8 = insn & 0xFF;
        let reg = |alu, flags, d, n, m| Op::Reg {
            alu,
            flags,
            d,
            n,
            m,
            shift: Shift::Lsl,
            amount: 0,
        };
        let sets_writes = SETS | WRITES;
        Some(match insn >> 10 {
            0b000000..=0b000101 => {
                // LSL, LSR, ASR (immediate) T1; MOVS (register) T2
                let (shift, amount) = alu::decode_imm_shift(insn >> 11, (insn >> 6) & 0x1F);
                Op::Reg {
                    alu: Alu::Mov,
                    flags: sets_writes,
                    d,
                    n: 0,
                    m: n,
                    shift,
                    amount: amount as u8,
                }
            }
            0b000110 => {
                let alu = if insn & 0x200 == 0 {
                    Alu::Add
                } else {
                    Alu::Sub
                };
                reg(alu, sets_writes, d, n, m)
            }
            0b000111 => Op::Imm {
                alu: if insn & 0x200 == 0 {
                    Alu::Add
                } else {
                    Alu::Sub
                },
                flags: sets_writes,
                dn: (d << 4) | n,
                imm: u32::from(m),
            },
            0b001000 | 0b001001 => Op::Imm {
                alu: Alu::Mov,
                flags: sets_writes,
                dn: dn8 << 4,
                imm: imm8,
            },
            0b001010 | 0b001011 => Op::Imm {
                alu: Alu::Sub,
                flags: SETS,
                dn: dn8,
                imm: imm8,
            },
            0b001100..=0b001111 => Op::Imm {
                alu: if insn & 0x800 == 0 {
                    Alu::Add
                } else {
                    Alu::Sub
                },
                flags: sets_writes,
                dn: (dn8 << 4) | dn8,
                imm: imm8,
            },
            0b010000 => {
                // data processing: Rdn and Rm
                let shift_reg = |shift| Op::ShiftReg { shift, dn: d, m: n };
                match (insn >> 6) & 0xF {
                    0b0000 => reg(Alu::And, sets_writes, d, d, n),
                    0b0001 => reg(Alu::Eor, sets_writes, d, d, n),
                    0b0010 => shift_reg(Shift::Lsl),
                    0b0011 => shift_reg(Shift::Lsr),
                    0b0100 => shift_reg(Shift::Asr),
                    0b0101 => reg(Alu::Adc, sets_writes, d, d, n),
                    0b0110 => reg(Alu::Sbc, sets_writes, d, d, n),
                    0b0111 => shift_reg(Shift::Ror),
                    0b1000 => reg(Alu::And, SETS, d, d, n),
                    0b1001 => Op::Imm {
                        alu: Alu::Rsb,
                        flags: sets_writes,
                        dn: (d << 4) | n,
                        imm: 0,
                    },
                    0b1010 => reg(Alu::Sub, SETS, d, d, n),
                    0b1011 => reg(Alu::Add, SETS, d, d, n),
                    0b1100 => reg(Alu::Orr, sets_writes, d, d, n),
                    0b1101 => Op::Muls { dn: d, m: n },
                    0b1110 => reg(Alu::Bic, sets_writes, d, d, n),
                    _ => reg(Alu::Mvn, sets_writes, d, d, n),
                }
            }
            0b010001 => {
                // special data, branch and exchange: high registers
                let m = (insn >> 3) & 0xF;
                let dn = ((insn >> 4) & 8) | (insn & 7);
                let (dn8, m8) = (dn as u8, m as u8);
                match (insn >> 6) & 0xF {
                    0b0000..=0b0011 if general(dn) && general(m) => {
                        reg(Alu::Add, WRITES, dn8, dn8, m8)
                    }
                    0b0101..=0b0111 if general(dn) && general(m) && (dn >= 8 || m >= 8) => {
                        reg(Alu::Sub, SETS, dn8, dn8, m8)
                    }
                    0b1000..=0b1011 if general(dn) && general(m) => {
                        reg(Alu::Mov, WRITES, dn8, 0, m8)
                    }
                    0b1100..=0b1111 if insn & 7 == 0 && general(m) => Op::BranchExchange {
                        link: insn & 0x80 != 0,
                        m: m8,
                    },
                    _ => return None,
                }
            }
            0b010010 | 0b010011 => Op::LoadLiteral {
                t: dn8,
                address: (pc & !3).wrapping_add(imm8 << 2),
            },
            0b010100..=0b100111 => {
                let load = insn & 0x800 != 0;
                let (size, offset) = match insn >> 12 {
                    0b0101 => {
                        // register offset
                        let (size, signed) = match (insn >> 9) & 7 {
                            0 | 4 => (4, false),
                            1 | 5 => (2, false),
                            2 | 6 => (1, false),
                            3 => (1, true),
                            _ => (2, true),
                        };
                        let load = (insn >> 9) & 7 >= 3;
                        return Some(if load {
                            Op::LoadReg {
                                size,
                                signed,
                                t: d,
                                n,
                                m,
                                shift: 0,
                            }
                        } else {
                            Op::StoreReg {
                                size,
                                t: d,
                                n,
                                m,
                                shift: 0,
                            }
                        });
                    }
                    0b0110 => (4, ((insn >> 6) & 0x1F) << 2),
                    0b0111 => (1, (insn >> 6) & 0x1F),
                    0b1000 => (2, ((insn >> 6) & 0x1F) << 1),
                    _ => {
                        // SP-relative
                        let (t, offset) = (dn8, (imm8 << 2) as u16);
                        return Some(if load {
                            Op::Load {
                                size: 4,
                                signed: false,
                                t,
                                n: 13,
                                offset,
                            }
                        } else {
                            Op::Store {
                                size: 4,
                                t,
                                n: 13,
                                offset,
                            }
                        });
                    }
                };
                let offset = offset as u16;
                if load {
                    Op::Load {
                        size,
                        signed: false,
                        t: d,
                        n,
                        offset,
                    }
                } else {
                    Op::Store {
                        size,
                        t: d,
                        n,
                        offset,
                    }
                }
            }
            0b101000 | 0b101001 => Op::Imm {
                // ADR
                alu: Alu::Mov,
                flags: WRITES,
                dn: dn8 << 4,
                imm: (pc & !3).wrapping_add(imm8 << 2),
            },
            0b101010 | 0b101011 => Op::AddSp {
                d: dn8,
                imm: (imm8 << 2) as u16,
            },
            0b101100..=0b101111 => {
                let op = (insn >> 5) & 0x7F;
                let imm7 = ((insn & 0x7F) << 2) as i32;
                match op {
                    0b0000000..=0b0000011 => Op::AdjustSp { delta: imm7 },
                    0b0000100..=0b0000111 => Op::AdjustSp { delta: -imm7 },
                    0b0001000..=0b0001111
                    | 0b0011000..=0b0011111
                    | 0b1001000..=0b1001111
                    | 0b1011000..=0b1011111
                        if self.has_thumb2() =>
                    {
                        let imm32 = ((insn >> 2) & 0x3E) | ((insn >> 3) & 0x40);
                        Op::CompareBranch {
                            nonzero: insn & 0x800 != 0,
                            n: d,
                            target: pc.wrapping_add(imm32),
                        }
                    }
                    0b0010000..=0b0010111 => Op::Extend {
                        kind: ((op >> 1) & 3) as u8,
                        d,
                        m: n,
                    },
                    _ => return None,
                }
            }
            0b110100..=0b110111 => {
                let cond = (insn >> 8) & 0xF;
                if cond >= 0b1110 {
                    return None;
                }
                Op::BranchCond {
                    cond: cond as u8,
                    target: pc.wrapping_add((((imm8 << 24) as i32) >> 23) as u32),
                }
            }
            0b111000 | 0b111001 => Op::Branch {
                target: pc.wrapping_add((((insn & 0x7FF) << 21) as i32 >> 20) as u32),
            },
            _ => return None,
        })
    }

    fn predecode32(&self, address: u32, insn: u32) -> Option<Op> {
        if !self.has_thumb2() {
            return None;
        }
        let pc = address.wrapping_add(4);
        let hw1 = insn >> 16;
        let n = hw1 & 0xF;
        let d = (insn >> 8) & 0xF;
        let t = (insn >> 12) & 0xF;
        let op2 = (insn >> 20) & 0x7F;
        match (insn >> 27) & 3 {
            0b01 if op2 & 0b1100000 == 0b0100000 => {
                // data processing (shifted register)
                if insn & 0x8000 != 0 {
                    return None;
                }
                let op = (hw1 >> 5) & 0xF;
                let s = hw1 & 0x10 != 0;
                let m = insn & 0xF;
                let alu = alu32(op, n)?;
                let flags = alu32_flags(alu, op, s, n, d, Some(m))?;
                let imm5 = ((insn >> 10) & 0x1C) | ((insn >> 6) & 3);
                let (shift, amount) = alu::decode_imm_shift((insn >> 4) & 3, imm5);
                Some(Op::Reg {
                    alu,
                    flags,
                    d: d as u8,
                    n: if general(n) { n as u8 } else { 0 },
                    m: m as u8,
                    shift,
                    amount: amount as u8,
                })
            }
            0b10 if insn & 0x8000 == 0 && op2 & 0b0100000 == 0 => {
                // data processing (modified immediate)
                let op = (hw1 >> 5) & 0xF;
                let s = hw1 & 0x10 != 0;
                let imm12 = ((hw1 & 0x400) << 1) | ((insn >> 4) & 0x700) | (insn & 0xFF);
                let (imm, _) = alu::thumb_expand_imm_c(imm12, false)?;
                let alu = alu32(op, n)?;
                let mut flags = alu32_flags(alu, op, s, n, d, None)?;
                if imm12 >> 10 != 0 {
                    flags |= IMM_CARRY;
                }
                let n = if general(n) { n } else { 0 };
                Some(Op::Imm {
                    alu,
                    flags,
                    dn: (((d & 0xF) << 4) | n) as u8,
                    imm,
                })
            }
            0b10 if insn & 0x8000 == 0 => {
                // data processing (plain binary immediate)
                let imm12 = ((hw1 & 0x400) << 1) | ((insn >> 4) & 0x700) | (insn & 0xFF);
                let imm16 = ((hw1 & 0xF) << 12) | imm12;
                if !general(d) {
                    return None;
                }
                match (hw1 >> 4) & 0x1F {
                    op @ (0b00000 | 0b01010) => {
                        let sub = op == 0b01010;
                        if n == 15 {
                            // ADR
                            let base = pc & !3;
                            let imm = if sub {
                                base.wrapping_sub(imm12)
                            } else {
                                base.wrapping_add(imm12)
                            };
                            return Some(Op::Imm {
                                alu: Alu::Mov,
                                flags: WRITES,
                                dn: (d << 4) as u8,
                                imm,
                            });
                        }
                        if !general(n) {
                            return None;
                        }
                        Some(Op::Imm {
                            alu: if sub { Alu::Sub } else { Alu::Add },
                            flags: WRITES,
                            dn: ((d << 4) | n) as u8,
                            imm: imm12,
                        })
                    }
                    0b00100 => Some(Op::Imm {
                        alu: Alu::Mov,
                        flags: WRITES,
                        dn: (d << 4) as u8,
                        imm: imm16,
                    }),
                    0b01100 => Some(Op::Movt {
                        d: d as u8,
                        imm: imm16 as u16,
                    }),
                    _ => None,
                }
            }
            0b10 => {
                // branches
                match (insn >> 12) & 7 {
                    0b000 | 0b010 if (hw1 >> 4) & 0b0111000 != 0b0111000 => {
                        let s = (hw1 >> 10) & 1;
                        let (j1, j2) = ((insn >> 13) & 1, (insn >> 11) & 1);
                        let imm = (s << 20)
                            | (j2 << 19)
                            | (j1 << 18)
                            | ((hw1 & 0x3F) << 12)
                            | ((insn & 0x7FF) << 1);
                        Some(Op::BranchCond {
                            cond: ((hw1 >> 6) & 0xF) as u8,
                            target: pc.wrapping_add(((imm << 11) as i32 >> 11) as u32),
                        })
                    }
                    0b001 | 0b011 => Some(Op::Branch {
                        target: pc.wrapping_add(branch_offset24(insn)),
                    }),
                    0b101 | 0b111 => Some(Op::BranchLink {
                        target: pc.wrapping_add(branch_offset24(insn)),
                    }),
                    _ => None,
                }
            }
            0b11 => {
                // single loads and stores, the immediate (12-bit), register
                // and literal forms
                if !general(t) {
                    return None;
                }
                let t8 = t as u8;
                let imm12 = insn & 0xFFF;
                let register = (insn >> 6) & 0x3F == 0;
                let m = insn & 0xF;
                let base = |n: u32| (general(n) || n == 13).then_some(n as u8);
                if op2 & 0b1110001 == 0 {
                    let op1 = (hw1 >> 5) & 7;
                    let size = match op1 & 3 {
                        0 => 1,
                        1 => 2,
                        2 => 4,
                        _ => return None,
                    };
                    let n = base(n)?;
                    return if op1 & 4 != 0 {
                        Some(Op::Store {
                            size,
                            t: t8,
                            n,
                            offset: imm12 as u16,
                        })
                    } else if register && general(m) {
                        Some(Op::StoreReg {
                            size,
                            t: t8,
                            n,
                            m: m as u8,
                            shift: ((insn >> 4) & 3) as u8,
                        })
                    } else {
                        None
                    };
                }
                let size = match op2 & 0b1100111 {
                    0b0000001 => 1,
                    0b0000011 => 2,
                    0b0000101 => 4,
                    _ => return None,
                };
                let op1 = (hw1 >> 7) & 3;
                let signed = op1 & 2 != 0;
                if n == 15 {
                    return (size == 4 && !signed).then(|| {
                        let base = pc & !3;
                        Op::LoadLiteral {
                            t: t8,
                            address: if insn & (1 << 23) != 0 {
                                base.wrapping_add(imm12)
                            } else {
                                base.wrapping_sub(imm12)
                            },
                        }
                    });
                }
                let n = base(n)?;
                if op1 & 1 != 0 && (size != 4 || !signed) {
                    Some(Op::Load {
                        size,
                        signed,
                        t: t8,
                        n,
                        offset: imm12 as u16,
                    })
                } else if op1 & 1 == 0 && register && general(m) && (size != 4 || !signed) {
                    Some(Op::LoadReg {
                        size,
                        signed,
                        t: t8,
                        n,
                        m: m as u8,
                        shift: ((insn >> 4) & 3) as u8,
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// R0-R12 or LR.
    #[inline(always)]
    fn gr(&self, r: u8) -> u32 {
        if r < 13 {
            self.regs[r as usize]
        } else {
            self.lr
        }
    }

    #[inline(always)]
    fn set_gr(&mut self, r: u8, value: u32) {
        if r < 13 {
            self.regs[r as usize] = value;
        } else {
            self.lr = value;
        }
    }

    /// R0-R12, SP or LR as the base of an access.
    #[inline(always)]
    fn base_r(&self, r: u8) -> u32 {
        if r == 13 { self.r(13) } else { self.gr(r) }
    }

    #[inline(always)]
    fn nzcv(&mut self, result: u32, c: bool, v: bool) {
        self.xpsr = (self.xpsr & 0x0FFF_FFFF)
            | (result & 0x8000_0000)
            | (u32::from(result == 0) << 30)
            | (u32::from(c) << 29)
            | (u32::from(v) << 28);
    }

    #[inline(always)]
    fn nzc(&mut self, result: u32, c: bool) {
        self.xpsr = (self.xpsr & 0x1FFF_FFFF)
            | (result & 0x8000_0000)
            | (u32::from(result == 0) << 30)
            | (u32::from(c) << 29);
    }

    #[inline(always)]
    fn alu(&mut self, alu: Alu, flags: u8, d: u8, a: u32, b: u32, carry: bool) {
        let (result, c, v, logical) = match alu {
            Alu::And => (a & b, carry, false, true),
            Alu::Bic => (a & !b, carry, false, true),
            Alu::Orr => (a | b, carry, false, true),
            Alu::Orn => (a | !b, carry, false, true),
            Alu::Eor => (a ^ b, carry, false, true),
            Alu::Mov => (b, carry, false, true),
            Alu::Mvn => (!b, carry, false, true),
            Alu::Add => {
                let (r, c, v) = alu::add_with_carry(a, b, false);
                (r, c, v, false)
            }
            Alu::Adc => {
                let (r, c, v) = alu::add_with_carry(a, b, self.get_c());
                (r, c, v, false)
            }
            Alu::Sbc => {
                let (r, c, v) = alu::add_with_carry(a, !b, self.get_c());
                (r, c, v, false)
            }
            Alu::Sub => {
                let (r, c, v) = alu::add_with_carry(a, !b, true);
                (r, c, v, false)
            }
            Alu::Rsb => {
                let (r, c, v) = alu::add_with_carry(!a, b, true);
                (r, c, v, false)
            }
        };
        if flags & WRITES != 0 {
            self.set_gr(d, result);
        }
        if flags & SETS != 0 {
            if logical {
                self.nzc(result, c);
            } else {
                self.nzcv(result, c, v);
            }
        }
    }

    /// Runs `op`, the instruction at `insn_addr`, PC already at the next
    /// one. On an error nothing is changed but PC.
    #[inline(always)]
    pub(super) fn run_op(&mut self, op: Op) -> Result<(), Fault> {
        match op {
            Op::Imm {
                alu,
                flags,
                dn,
                imm,
            } => {
                let carry = if flags & IMM_CARRY != 0 {
                    imm >> 31 != 0
                } else {
                    self.get_c()
                };
                self.alu(alu, flags, dn >> 4, self.gr(dn & 0xF), imm, carry);
            }
            Op::Reg {
                alu,
                flags,
                d,
                n,
                m,
                shift,
                amount,
            } => {
                let (b, carry) = alu::shift_c(self.gr(m), shift, u32::from(amount), self.get_c());
                self.alu(alu, flags, d, self.gr(n), b, carry);
            }
            Op::ShiftReg { shift, dn, m } => {
                let amount = self.gr(m) & 0xFF;
                let (result, carry) = alu::shift_c(self.gr(dn), shift, amount, self.get_c());
                self.set_gr(dn, result);
                self.nzc(result, carry);
            }
            Op::Muls { dn, m } => {
                let result = self.gr(dn).wrapping_mul(self.gr(m));
                self.set_gr(dn, result);
                self.update_nz(result);
            }
            Op::Movt { d, imm } => {
                let value = (u32::from(imm) << 16) | (self.gr(d) & 0xFFFF);
                self.set_gr(d, value);
            }
            Op::Extend { kind, d, m } => {
                let value = self.gr(m);
                let result = match kind {
                    0 => value as u16 as i16 as u32,
                    1 => value as u8 as i8 as u32,
                    2 => value & 0xFFFF,
                    _ => value & 0xFF,
                };
                self.set_gr(d, result);
            }
            Op::Load {
                size,
                signed,
                t,
                n,
                offset,
            } => {
                let address = self.base_r(n).wrapping_add(u32::from(offset));
                let value = self.mem_u(address, u32::from(size))?;
                self.set_gr(t, extend(value, size, signed));
            }
            Op::Store { size, t, n, offset } => {
                let address = self.base_r(n).wrapping_add(u32::from(offset));
                self.set_mem_u(address, u32::from(size), self.gr(t))?;
            }
            Op::LoadReg {
                size,
                signed,
                t,
                n,
                m,
                shift,
            } => {
                let address = self.base_r(n).wrapping_add(self.gr(m) << shift);
                let value = self.mem_u(address, u32::from(size))?;
                self.set_gr(t, extend(value, size, signed));
            }
            Op::StoreReg {
                size,
                t,
                n,
                m,
                shift,
            } => {
                let address = self.base_r(n).wrapping_add(self.gr(m) << shift);
                self.set_mem_u(address, u32::from(size), self.gr(t))?;
            }
            Op::LoadLiteral { t, address } => {
                let value = self.mem_u(address, 4)?;
                self.set_gr(t, value);
            }
            Op::Branch { target } => self.pc = target,
            Op::BranchCond { cond, target } => {
                if self.condition_passed(u32::from(cond)) {
                    self.pc = target;
                }
            }
            Op::BranchLink { target } => {
                self.lr = self.insn_addr.wrapping_add(4) | 1;
                self.pc = target;
            }
            Op::CompareBranch { nonzero, n, target } => {
                if nonzero != (self.gr(n) == 0) {
                    self.pc = target;
                }
            }
            Op::BranchExchange { link, m } => {
                let target = self.gr(m);
                if link {
                    self.lr = self.insn_addr.wrapping_add(2) | 1;
                    self.blx_write_pc(target);
                } else {
                    self.bx_write_pc(target)?;
                }
            }
            Op::AdjustSp { delta } => {
                let value = self.r(13).wrapping_add(delta as u32);
                self.set_r(13, value);
            }
            Op::AddSp { d, imm } => {
                let value = self.r(13).wrapping_add(u32::from(imm));
                self.set_gr(d, value);
            }
            Op::Handler { .. } | Op::Stop => unreachable!("not pre-decoded"),
        }
        Ok(())
    }
}

/// A loaded value of `size` bytes, sign-extended if `signed`.
#[inline(always)]
fn extend(value: u32, size: u8, signed: bool) -> u32 {
    match (size, signed) {
        (1, true) => value as u8 as i8 as u32,
        (2, true) => value as u16 as i16 as u32,
        _ => value,
    }
}

#[cfg(test)]
#[path = "ops_tests.rs"]
mod tests;
