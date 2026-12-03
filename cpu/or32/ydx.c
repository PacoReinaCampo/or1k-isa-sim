/* ydx.c -- Tensor jobs.

   This file is part of the OpenRISC 1000 Architectural Simulator.

   This program is free software; you can redistribute it and/or modify it
   under the terms of the GNU General Public License as published by the Free
   Software Foundation; either version 3 of the License, or (at your option)
   any later version.  */

/* The simulated platform uses custom SPR group 24 for ORWDX/ORYDX.
   Tensor agents share memory and run in deterministic round-robin order.
   They receive the argument in r3 and return through r9, with no implicit
   stack.  An exception terminates the current agent and records its vector. */
#define OR1K_EXT_SPR_GROUP (24 << MAX_SPRS_PER_GRP_BITS)
#define TENSOR_QUEUE_SIZE 4
#define TENSOR_AGENT_COUNT 4
#define TENSOR_AGENT_RETURN (UINT32_MAX - 3)

enum tensor_status
{
  TENSOR_PENDING, TENSOR_SUCCESS, TENSOR_FAULT, TENSOR_INVALID
};

struct tensor_agent
{
  struct cpu_state cpu;
  oraddr_t next_pc;
  oraddr_t completion;
  enum tensor_status status;
};

struct tensor_job
{
  uint32_t id;
  uint32_t context;
  int single;
  unsigned int agent_count;
  struct tensor_agent agents[TENSOR_AGENT_COUNT];
};

static struct tensor_job tensor_jobs[TENSOR_QUEUE_SIZE];
static struct cpu_state tensor_supervisor;
static uint32_t tensor_next_id;
static int tensor_running;
static oraddr_t tensor_fault;

int
or1k_tensor_agent_exception (oraddr_t vector)
{
  if (!tensor_running)
    return 0;
  if (!tensor_fault)
    tensor_fault = vector;
  except_pending = 1;
  return 1;
}

/* A store anywhere in shared memory invalidates a matching reservation
   in another execution context, including the paused supervisor.  */
void
or1k_tensor_invalidate_reservations (oraddr_t address)
{
  unsigned int i, j;
  oraddr_t word = address & ~UINT32_C (3);

  if (tensor_running && tensor_supervisor.loadlock_addr == word)
    tensor_supervisor.loadlock_active = 0;

  for (i = 0; i < TENSOR_QUEUE_SIZE; ++i)
    if (tensor_jobs[i].id)
      for (j = 0; j < tensor_jobs[i].agent_count; ++j)
        if (tensor_jobs[i].agents[j].cpu.loadlock_addr == word)
          tensor_jobs[i].agents[j].cpu.loadlock_active = 0;
}

static uint32_t
tensor_context (void)
{
  uint32_t sr = cpu_state.sprs[SPR_SR];
  return (sr & SPR_SR_CE) ? sr & (SPR_SR_CE | SPR_SR_CID) : 0;
}

static int
tensor_read_record (oraddr_t base, unsigned int index, unsigned int words,
                    uint32_t *record)
{
  uint64_t address = (uint64_t) base + (uint64_t) index * words * 4;
  unsigned int i;
  if (address + words * 4 - 1 > UINT32_MAX)
    return 0;
  for (i = 0; i < words; ++i)
    {
      record[i] = eval_mem32 (address + 4 * i, &breakpoint);
      if (except_pending || breakpoint)
        return 0;
    }
  return 1;
}

static struct tensor_job *
tensor_find (uint32_t id, uint32_t context, int single)
{
  unsigned int i;
  for (i = 0; id && i < TENSOR_QUEUE_SIZE; ++i)
    if (tensor_jobs[i].id == id && tensor_jobs[i].context == context
        && tensor_jobs[i].single == single)
      return &tensor_jobs[i];
  return NULL;
}

static uint32_t
tensor_launch (oraddr_t address, int single)
{
  uint32_t header[5], buffer[4], shape[2], records[TENSOR_AGENT_COUNT][3];
  struct tensor_job *job = NULL;
  unsigned int i, axis;

  for (i = 0; i < TENSOR_QUEUE_SIZE; ++i)
    if (!tensor_jobs[i].id)
      {
        job = &tensor_jobs[i];
        break;
      }
  if (!job || !tensor_read_record (address, 0, 5, header)
      || header[0] != 1 || header[3] == 0
      || header[3] > (single ? 1 : TENSOR_AGENT_COUNT))
    return 0;

  for (i = 0; i < header[1]; ++i)
    {
      if (!tensor_read_record (header[2], i, 4, buffer) || buffer[1] > 6)
        return 0;
      for (axis = 0; axis < buffer[2]; ++axis)
        if (!tensor_read_record (buffer[3], axis, 2, shape))
          return 0;
    }

  for (i = 0; i < header[3]; ++i)
    {
      if (!tensor_read_record (header[4], i, 3, records[i])
          || (records[i][0] & 3) || records[i][0] == TENSOR_AGENT_RETURN
          || (records[i][2] & 3) || records[i][2] > UINT32_MAX - 7)
        return 0;
    }

  for (i = 0; i < header[3]; ++i)
    {
      struct tensor_agent *agent = &job->agents[i];
      memset (agent, 0, sizeof *agent);
      agent->cpu.reg[3] = records[i][1];
      agent->cpu.reg[LINK_REGNO] = TENSOR_AGENT_RETURN;
      agent->cpu.pc = records[i][0];
      agent->next_pc = agent->cpu.pc + 4;
      agent->completion = records[i][2];
      agent->cpu.sprs[SPR_SR] = SPR_SR_FO
        | (cpu_state.sprs[SPR_SR] & (SPR_SR_IME | SPR_SR_DME | SPR_SR_CE | SPR_SR_CID));
      agent->cpu.sprs[SPR_UPR] = cpu_state.sprs[SPR_UPR];
      agent->cpu.sprs[SPR_CPUCFGR] = cpu_state.sprs[SPR_CPUCFGR];
      /* Snapshot the submitting context's address translation tables. */
      memcpy (agent->cpu.sprs + SPRGROUP_DMMU, cpu_state.sprs + SPRGROUP_DMMU,
              2 * MAX_SPRS_PER_GRP * sizeof (uorreg_t));
      set_mem32 (agent->completion + 4, 0, &breakpoint);
      if (!except_pending && !breakpoint)
        set_mem32 (agent->completion, TENSOR_PENDING, &breakpoint);
      if (except_pending || breakpoint)
        return 0;
    }

  sbuf_load ();
  job->agent_count = header[3];
  job->context = tensor_context ();
  job->single = single;
  /* The queue is bounded.  Do not recycle a live ID after wraparound. */
  do
    {
      uint32_t candidate = ++tensor_next_id;
      if (!candidate)
        continue;
      for (i = 0; i < TENSOR_QUEUE_SIZE && tensor_jobs[i].id != candidate; ++i)
        continue;
      if (i == TENSOR_QUEUE_SIZE)
        job->id = candidate;
    }
  while (!job->id);
  return job->id;
}

static void
tensor_step (struct tensor_agent *agent)
{
  oraddr_t saved_pcnext = pcnext;
  int saved_delay = next_delay_insn, saved_pending = except_pending;
  int saved_breakpoint = breakpoint, saved_stats = do_stats;

  tensor_supervisor = cpu_state;
  cpu_state = agent->cpu;
  pcnext = agent->next_pc;
  next_delay_insn = 0;
  except_pending = 0;
  breakpoint = 0;
  do_stats = 0;
  tensor_fault = 0;
  tensor_running = 1;

  cpu_state.iqueue.insn_addr = cpu_state.pc;
  cpu_state.iqueue.insn = eval_insn (cpu_state.pc, &breakpoint);
  if (!except_pending && !breakpoint)
    decode_execute (&cpu_state.iqueue);
  if (breakpoint && !tensor_fault)
    tensor_fault = EXCEPT_TRAP;
  update_pc ();

  if (tensor_fault || cpu_state.pc == TENSOR_AGENT_RETURN)
    {
      agent->status = tensor_fault ? TENSOR_FAULT : TENSOR_SUCCESS;
      except_pending = 0;
      breakpoint = 0;
      sbuf_load ();
      set_mem32 (agent->completion + 4, tensor_fault, &breakpoint);
      if (!except_pending && !breakpoint)
        set_mem32 (agent->completion, agent->status, &breakpoint);
      if (except_pending || breakpoint)
        agent->status = TENSOR_FAULT;
    }

  agent->cpu = cpu_state;
  agent->next_pc = pcnext;
  tensor_running = 0;
  cpu_state = tensor_supervisor;
  pcnext = saved_pcnext;
  next_delay_insn = saved_delay;
  except_pending = saved_pending;
  breakpoint = saved_breakpoint;
  do_stats = saved_stats;
}

static enum tensor_status
tensor_status (const struct tensor_job *job)
{
  enum tensor_status status = TENSOR_SUCCESS;
  unsigned int i;

  if (!job)
    return TENSOR_INVALID;
  for (i = 0; i < job->agent_count; ++i)
    {
      if (job->agents[i].status == TENSOR_PENDING)
        return TENSOR_PENDING;
      if (job->agents[i].status == TENSOR_FAULT)
        status = TENSOR_FAULT;
    }
  return status;
}

static void
tensor_schedule (void)
{
  unsigned int i, j;
  for (i = 0; i < TENSOR_QUEUE_SIZE; ++i)
    if (tensor_jobs[i].id)
      for (j = 0; j < tensor_jobs[i].agent_count; ++j)
        if (tensor_jobs[i].agents[j].status == TENSOR_PENDING)
          tensor_step (&tensor_jobs[i].agents[j]);
}

static void
tensor_execute (uint32_t insn, int single)
{
  unsigned int op = insn & 3;
  unsigned int dest = (insn >> 21) & 31, src = (insn >> 16) & 31;
  uint32_t value = evalsim_reg (src), result;
  struct tensor_job *job;

  if (!(cpu_state.sprs[SPR_SR] & SPR_SR_SM) || (op == 0 && dest == 0))
    {
      except_handle (EXCEPT_ILLEGAL, cpu_state.pc);
      return;
    }

  if (op == 0)
    result = tensor_launch (value, single);
  else
    {
      job = tensor_find (value, tensor_context (), single);
      result = tensor_status (job);
      if (op == 2 && job)
        {
          while (result == TENSOR_PENDING)
            {
              tensor_schedule ();
              result = tensor_status (job);
            }
          sbuf_load ();
          job->id = 0;
        }
    }

  if (!except_pending && !breakpoint)
    setsim_reg (dest, result);
}

static void
tensor_reset (void)
{
  unsigned int i;
  for (i = 0; i < TENSOR_QUEUE_SIZE; ++i)
    tensor_jobs[i].id = 0;
  tensor_running = 0;
  tensor_next_id = 0;
  cpu_state.sprs[SPR_UPR] |= UINT32_C (0x01000000);
  cpu_state.sprs[OR1K_EXT_SPR_GROUP] = 0x103;
  cpu_state.sprs[OR1K_EXT_SPR_GROUP + 1] = 1;
  cpu_state.sprs[OR1K_EXT_SPR_GROUP + 2] = TENSOR_AGENT_COUNT;
}
