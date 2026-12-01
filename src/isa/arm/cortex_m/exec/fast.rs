//! The fast loop: [`CortexMCpu::run_fast`] runs instructions one after the
//! other, doing once for the whole run the work that `step` does before each
//! one (looking for an exception to take, counting SysTick, saving the
//! registers, fetching and splitting the encoding), and finding the
//! instructions in a cache of the decoded encodings.
//!
//! It runs an instruction only where the result is the one `step` gives:
//! the instructions that change what can interrupt the core or wait for it
//! (MSR, MRS, CPS, SVC, WFI, WFE, SEV, BKPT, UDF), the coprocessor and
//! Floating-point instructions and the exclusive accesses stop the run
//! before them; an instruction whose access is not to plain memory (a device,
//! the Private Peripheral Bus), which faults, or which returns from an
//! exception is undone (its registers as before it) and stops the run. The
//! caller then runs that instruction with `step`.
//!
//! The cache holds the encodings read from plain memory. A write to a 4 KiB
//! page holding cached encodings, by the core or reported by the caller
//! ([`CortexMCpu::note_write`]), empties it; a write by the instruction
//! running also ends the run after it, the next instructions perhaps being
//! new ones.

use super::super::cpu::CortexMCpu;
use super::{XPSR_IT_MASK, XPSR_T};
use crate::isa::arm::common::cpu::CpuExit;

/// Entries of the cache: an instruction by its address, halfword aligned.
const ENTRIES: usize = 1 << 14;
const PAGE_SHIFT: u32 = 12;
/// Words of the map of the pages holding cached encodings, one bit a page.
const PAGE_WORDS: usize = 1 << (32 - PAGE_SHIFT - 6);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// 16 or 32 bits, with no memory access.
    Narrow,
    Wide,
    /// 16 or 32 bits, with memory accesses: the registers are saved before
    /// it, an access refused leaving it partly done.
    NarrowMemory,
    WideMemory,
    /// For `step`.
    Stop,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    address: u32,
    insn: u32,
    kind: Kind,
}

/// No instruction is at an odd address.
const EMPTY: Entry = Entry {
    address: 1,
    insn: 0,
    kind: Kind::Stop,
};

/// The decoded encodings, and the pages they come from.
#[derive(Clone, Debug, Default)]
pub(in crate::isa::arm::cortex_m) struct Decoded {
    entries: Vec<Entry>,
    pages: Vec<u64>,
}

impl Decoded {
    fn ensure(&mut self) {
        if self.entries.is_empty() {
            self.entries = vec![EMPTY; ENTRIES];
            self.pages = vec![0; PAGE_WORDS];
        }
    }

    fn mark(&mut self, address: u32) {
        let page = (address >> PAGE_SHIFT) as usize;
        self.pages[page / 64] |= 1 << (page % 64);
    }

    fn marked(&self, page: u32) -> bool {
        self.pages[(page / 64) as usize] & (1 << (page % 64)) != 0
    }

    /// A write of `len` bytes at `address`: whether it reaches a page of
    /// cached encodings, which are then all forgotten.
    pub(in crate::isa::arm::cortex_m) fn written(&mut self, address: u32, len: u32) -> bool {
        if self.pages.is_empty() {
            return false;
        }
        let first = address >> PAGE_SHIFT;
        let last = address.saturating_add(len.max(1) - 1) >> PAGE_SHIFT;
        if !(first..=last).any(|page| self.marked(page)) {
            return false;
        }
        self.forget();
        true
    }

    pub(in crate::isa::arm::cortex_m) fn forget(&mut self) {
        self.entries.fill(EMPTY);
        self.pages.fill(0);
    }
}

/// What the fast loop does with an encoding (A5.2 and A5.3).
fn kind(hw1: u16, hw2: u16) -> Kind {
    let wide = hw1 >> 11 >= 0b11101;
    if !wide {
        let stop = hw1 & 0xFFE0 == 0xB660 // CPS
            || hw1 & 0xFE00 == 0xDE00 // UDF, SVC
            || hw1 & 0xFF00 == 0xBE00 // BKPT
            || (hw1 & 0xFF0F == 0xBF00 && (hw1 >> 4) & 0xF >= 2); // WFE, WFI, SEV
        let memory = (0x4800..0xA000).contains(&hw1) // loads and stores
            || hw1 & 0xF600 == 0xB400 // PUSH, POP
            || hw1 & 0xF000 == 0xC000; // LDM, STM
        return match (stop, memory) {
            (true, _) => Kind::Stop,
            (false, true) => Kind::NarrowMemory,
            (false, false) => Kind::Narrow,
        };
    }
    // the coprocessor and Floating-point instructions
    if hw1 & 0xEC00 == 0xEC00 {
        return Kind::Stop;
    }
    // branches and miscellaneous control: MSR, the hints, MRS, UDF
    if hw1 & 0xF800 == 0xF000 && hw2 & 0x8000 != 0 && hw2 & 0x5000 == 0 {
        let op1 = (hw1 >> 4) & 0x7F;
        if matches!(op1, 0x38 | 0x39 | 0x3A | 0x3E | 0x3F | 0x7F) {
            return Kind::Stop;
        }
    }
    // the load/store multiple, dual, exclusive and table branch space
    if hw1 & 0xFE00 == 0xE800 {
        let exclusive = matches!(hw1 & 0xFFF0, 0xE840 | 0xE850 | 0xE8C0)
            || (hw1 & 0xFFF0 == 0xE8D0 && (hw2 >> 4) & 0xF >= 4);
        return if exclusive {
            Kind::Stop
        } else {
            Kind::WideMemory
        };
    }
    // the single loads and stores, and the memory hints
    if hw1 & 0xFE00 == 0xF800 {
        return Kind::WideMemory;
    }
    Kind::Wide
}

impl CortexMCpu {
    /// Runs at most `limit` instructions in the fast loop (see the module),
    /// and returns how many ran: fewer when an instruction must run with
    /// `step`, when the run reaches an address of
    /// [`CortexMCpu::set_fast_stops`] (other than the one it starts from),
    /// or when SysTick will raise its
    /// interrupt at the last of them; none while the core sleeps or is
    /// halted, has an exception to look at, or has breakpoints. The state
    /// after the run is the one as many calls of `step` give.
    pub fn run_fast(&mut self, limit: u64) -> u64 {
        if limit == 0
            || self.halted
            || self.sleeping
            || self.xpsr & XPSR_T == 0
            || !self.breakpoints.is_empty()
            || self.exception_waiting()
        {
            return 0;
        }
        let mut limit = limit;
        // SysTick counts before each instruction: its interrupt is taken
        // after the instruction at which it reaches zero
        let systick = self.systick();
        if systick.is_interrupt_enabled()
            && systick.uses_processor_clock()
            && let Some(cycles) = systick.cycles_until_tick()
        {
            limit = limit.min(cycles);
        }
        self.decoded.ensure();
        self.fast = true;
        let mut ran = 0;
        while ran < limit {
            let address = self.pc;
            // a stop is a place the run reaches, not the one it starts from
            if ran > 0 && !self.fast_stops.is_empty() && self.fast_stops.contains(&address) {
                break;
            }
            let index = (address as usize >> 1) & (ENTRIES - 1);
            let mut entry = self.decoded.entries[index];
            if entry.address != address {
                entry = self.decode(address);
                self.decoded.entries[index] = entry;
            }
            let (wide, memory) = match entry.kind {
                Kind::Narrow => (false, false),
                Kind::Wide => (true, false),
                Kind::NarrowMemory => (false, true),
                Kind::WideMemory => (true, true),
                Kind::Stop => break,
            };
            let saved =
                memory.then_some((self.regs, self.sp_main, self.sp_process, self.lr, self.xpsr));
            // outside an IT block (most of the time) ITAdvance changes nothing
            let in_it = self.xpsr & XPSR_IT_MASK != 0;
            self.insn_addr = address;
            self.pc = address.wrapping_add(if wide { 4 } else { 2 });
            self.it_rewritten = false;
            let skipped = in_it && {
                let it = self.it_state();
                it & 0xF != 0 && !self.condition_passed(it >> 4)
            };
            let result = if skipped {
                Ok(CpuExit::Continue)
            } else if wide {
                self.execute32(entry.insn)
            } else {
                self.execute16(entry.insn as u16)
            };
            if !matches!(result, Ok(CpuExit::Continue)) {
                // undone: `step` runs it
                self.pc = address;
                if let Some((regs, sp_main, sp_process, lr, xpsr)) = saved {
                    self.regs = regs;
                    self.sp_main = sp_main;
                    self.sp_process = sp_process;
                    self.lr = lr;
                    self.xpsr = xpsr;
                }
                break;
            }
            if in_it && !self.it_rewritten {
                self.it_advance();
            }
            ran += 1;
            if self.code_changed {
                break;
            }
        }
        self.fast = false;
        self.code_changed = false;
        if ran > 0 {
            self.insn_count = self.insn_count.wrapping_add(ran);
            self.cycle_count = self.cycle_count.wrapping_add(ran);
            if self.systick().uses_processor_clock() {
                self.systick_mut().tick(ran);
            }
        }
        ran
    }

    /// The addresses at which [`CortexMCpu::run_fast`] stops, before the
    /// instruction there (for a caller that looks at those places).
    pub fn set_fast_stops(&mut self, addresses: &[u32]) {
        self.fast_stops.clear();
        self.fast_stops.extend(addresses.iter().map(|a| a & !1));
    }

    /// Tells the core that `len` bytes at `address` were written by another
    /// master (a DMA, a flash erase, a loader): cached encodings there are
    /// forgotten.
    pub fn note_write(&mut self, address: u32, len: u32) {
        self.decoded.written(address, len);
    }

    /// Forgets all the cached encodings.
    pub fn forget_decoded(&mut self) {
        self.decoded.forget();
    }

    /// Whether an exception would be taken before the next instruction:
    /// then `step` takes it. One pending but masked leaves the loop running,
    /// nothing in it changing the masks or the priorities.
    fn exception_waiting(&self) -> bool {
        self.exception_to_take().is_some()
    }

    /// The encoding at `address`, read from plain memory, and its kind.
    fn decode(&mut self, address: u32) -> Entry {
        let mut hw = [0u8; 4];
        if !self.memory.read_plain(u64::from(address), &mut hw[..2]) {
            return Entry {
                address,
                insn: 0,
                kind: Kind::Stop,
            };
        }
        let hw1 = u16::from_le_bytes([hw[0], hw[1]]);
        let wide = hw1 >> 11 >= 0b11101;
        if wide && !self.memory.read_plain(u64::from(address) + 2, &mut hw[2..]) {
            return Entry {
                address,
                insn: 0,
                kind: Kind::Stop,
            };
        }
        let hw2 = u16::from_le_bytes([hw[2], hw[3]]);
        self.decoded.mark(address);
        if wide {
            self.decoded.mark(address.wrapping_add(2));
        }
        Entry {
            address,
            insn: if wide {
                (u32::from(hw1) << 16) | u32::from(hw2)
            } else {
                u32::from(hw1)
            },
            kind: kind(hw1, hw2),
        }
    }
}

#[cfg(test)]
#[path = "fast_tests.rs"]
mod tests;
