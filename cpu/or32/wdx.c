/* wdx.c -- Packed matrix and tensor instructions.

   This file is part of the OpenRISC 1000 Architectural Simulator.

   This program is free software; you can redistribute it and/or modify it
   under the terms of the GNU General Public License as published by the Free
   Software Foundation; either version 3 of the License, or (at your option)
   any later version.  */

/* ORWDX32 and ORYDX32 store packed elements in a single GPR.
   Element zero occupies the least significant bits of the register.  */
static int32_t
packed_signed (uint32_t value, unsigned int width)
{
  uint32_t sign = UINT32_C (1) << (width - 1);
  return (int32_t) (value ^ sign) - (int32_t) sign;
}

static int32_t
packed_saturate (int32_t value, unsigned int width, int is_signed)
{
  int32_t min = is_signed ? -(1 << (width - 1)) : 0;
  int32_t max = is_signed ? (1 << (width - 1)) - 1 : (1 << width) - 1;
  return value < min ? min : value > max ? max : value;
}

static int
packed_compare (unsigned int condition, int32_t a, int32_t b)
{
  switch (condition)
    {
    case 0: return a == b;
    case 1: return a >= b;
    case 2: return a > b;
    case 3: return a <= b;
    case 4: return a < b;
    default: return a != b;
    }
}

static uint32_t
packed_result (unsigned int op, uint32_t old, uint32_t a, uint32_t b)
{
  unsigned int width, pos, shift;
  uint32_t mask, result = 0;

  switch (op)
    {
    case 0x38: return a & b;
    case 0x5d: return ~(a & b);
    case 0x5e: return ~(a | b);
    case 0x5f: return a | b;
    case 0x6b: return a << (b & 31);
    case 0x70: return a >> (b & 31);
    case 0x7b: return a ^ b;
    }

  /* Comparison fields encode six predicates in pairs of lane sizes. */
  if (op < 0x30 || (op >= 0x40 && op <= 0x4b))
    {
      unsigned int pred = (op & 15) / 2;
      int all = op < 0x20;
      int any = op >= 0x20 && op < 0x30;
      width = 8U << (op & 1);
      mask = (1U << width) - 1;
      for (pos = 0; pos < 32; pos += width)
        {
          int match = packed_compare (pred, packed_signed ((a >> pos) & mask, width),
                                      packed_signed ((b >> pos) & mask, width));
          if ((all && !match) || (any && match))
            return match ? UINT32_MAX : 0;
          if (match)
            result |= mask << pos;
        }
      return all ? UINT32_MAX : result;
    }

  if (op >= 0x60 && op <= 0x65)
    {
      unsigned int in_width = 8U << (op & 1);
      width = in_width / 2;
      mask = (1U << width) - 1;
      for (pos = 0; pos < 32; pos += width)
        {
          uint32_t src = pos < 16 ? b : a;
          uint32_t lane = (src >> (2 * (pos % 16))) & ((1U << in_width) - 1);
          if (op >= 0x64)
            lane = packed_saturate (lane, width, 0);
          else if (op >= 0x62)
            lane = packed_saturate (packed_signed (lane, in_width), width, 1);
          result |= (lane & mask) << pos;
        }
      return result;
    }

  if (op == 0x66)
    {
      for (pos = 0; pos < 32; pos += 4)
        result |= ((a >> (4 * ((b >> pos) & 7))) & 15) << pos;
      return result;
    }

  switch (op)
    {
    case 0x39: case 0x55: case 0x57: case 0x59:
    case 0x67: case 0x69: case 0x6c: case 0x6e:
    case 0x71: case 0x73: case 0x75: case 0x77: case 0x79:
      width = 8;
      break;
    case 0x3a: case 0x54: case 0x56: case 0x58: case 0x5a: case 0x5b:
    case 0x5c: case 0x68: case 0x6a: case 0x6d: case 0x6f: case 0x72:
    case 0x74: case 0x76: case 0x78: case 0x7a:
      width = 16;
      break;
    default:
      width = 8U << (op & 1);
      break;
    }

  mask = (1U << width) - 1;
  for (pos = 0; pos < 32; pos += width)
    {
      uint32_t ua = (a >> pos) & mask, ub = (b >> pos) & mask, lane = 0;
      int32_t sa = packed_signed (ua, width), sb = packed_signed (ub, width);
      int32_t sd = packed_signed ((old >> pos) & mask, width);
      shift = ub & (width - 1);

      switch (op)
        {
        case 0x30: case 0x31: case 0x34: case 0x35: lane = ua + ub; break;
        case 0x32: case 0x33: lane = packed_saturate (sa + sb, width, 1); break;
        case 0x36: case 0x37: lane = packed_saturate (ua + ub, width, 0); break;
        case 0x39: case 0x3a: lane = (ua + ub) >> 1; break;
        case 0x54: lane = packed_saturate (sd + sa * sb, width, 1); break;
        case 0x55: case 0x56: lane = sa > sb ? ua : ub; break;
        case 0x57: case 0x58:
          lane = ((pos / width & 1 ? a : b) >> (pos / (2 * width) * width));
          break;
        case 0x59: case 0x5a: lane = sa < sb ? ua : ub; break;
        case 0x5b: lane = packed_saturate (sd - sa * sb, width, 1); break;
        case 0x5c: lane = packed_saturate (sa * sb, width, 1); break;
        case 0x67: case 0x68:
          lane = (ua << shift) | (ua >> ((width - shift) & (width - 1)));
          break;
        case 0x69: case 0x6a: lane = ua << shift; break;
        case 0x6c: case 0x6d: lane = ua >> shift; break;
        case 0x6e: case 0x6f: lane = sa >> shift; break;
        case 0x71: case 0x72: case 0x75: case 0x76: lane = ua - ub; break;
        case 0x73: case 0x74: lane = packed_saturate (sa - sb, width, 1); break;
        case 0x77: case 0x78: lane = ua >= ub ? ua - ub : 0; break;
        case 0x79: case 0x7a:
          lane = packed_signed ((a >> (pos / 2)) & ((1U << (width / 2)) - 1),
                                width / 2);
          break;
        }
      result |= (lane & mask) << pos;
    }
  return result;
}
